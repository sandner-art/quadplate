# SPDX-License-Identifier: GPL-3.0-or-later
"""v0.8 pipes, cables and ribs swept along a curve that hugs a target surface.

The curve (Bezier / NURBS / poly curve, or a mesh made of edges) is evaluated, split into paths at junction vertices
(degree >= 3), resampled by arc length and projected onto the target. Each sample gets a frame from the path tangent
and the surface normal (so the section never twists away from the surface) and the pipe centre is lifted by
Offset + half the section height. Sections are 4k-point rings (round or rounded-rect rib); open ends get a k x k quad
cap, so the whole sweep is quads only. Bends tighter than 1.25 x the radius are relaxed (the inside would fold).
Optional clamps at a spacing (one closed shell each: a ring round the pipe whose lower half widens into a saddle
foot resting on the surface), and a quad ball at each junction where three or more paths meet."""
import math, os, json
import bpy, bmesh
import numpy as np
from mathutils import Vector
from . import qp_forms as qf


def _graph_paths(V, E):
    """split an edge graph into paths between nodes of degree != 2; cycles come back closed"""
    adj = {}
    for a, b in E: adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    used = set(); paths = []; nodes = {v for v, n in adj.items() if len(n) != 2}
    def walk(s, nxt):
        path = [s, nxt]; used.add(frozenset((s, nxt)))
        while path[-1] not in nodes:
            cur = path[-1]; cand = [x for x in adj[cur] if frozenset((cur, x)) not in used]
            if not cand: break
            used.add(frozenset((cur, cand[0]))); path.append(cand[0])
            if path[-1] == path[0]: break
        return path
    for s in nodes:
        for n in adj[s]:
            if frozenset((s, n)) not in used: paths.append((walk(s, n), False))
    for s in adj:                              # pure cycles (no nodes)
        for n in adj[s]:
            if frozenset((s, n)) not in used:
                p = walk(s, n); paths.append((p[:-1] if p[-1] == p[0] else p, True))
    junctions = [v for v in nodes if len(adj[v]) >= 3]
    return [([V[i] for i in p], cyc) for p, cyc in paths if len(p) >= 2], [V[j] for j in junctions]


def curve_graph(cob, depsgraph=None):
    dg = depsgraph or bpy.context.evaluated_depsgraph_get()
    ev = cob.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        mw = cob.matrix_world
        V = [np.array(mw @ v.co) for v in me.vertices]; E = [tuple(e.vertices) for e in me.edges]
    finally:
        ev.to_mesh_clear()
    if not E: raise ValueError(f"pipe: '{cob.name}' has no edges / curve segments")
    # weld coincident points (spline ends that touch become junction or continuation nodes)
    key = {}; remap = []
    Vs = []
    for p in V:
        k = tuple(np.round(p / 1e-5).astype(np.int64))
        if k not in key: key[k] = len(Vs); Vs.append(p)
        remap.append(key[k])
    E2 = sorted({tuple(sorted((remap[a], remap[b]))) for a, b in E if remap[a] != remap[b]})
    return _graph_paths(Vs, E2)


def _resample(P, step, cyclic):
    P = np.asarray(P, float)
    if cyclic: P = np.vstack([P, P[:1]])
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    n = max(2 if not cyclic else 4, int(math.ceil(L[-1] / max(step, 1e-4))))
    s = np.linspace(0, L[-1], n + 1)
    Q = np.c_[[np.interp(s, L, P[:, i]) for i in range(3)]].T
    return (Q[:-1] if cyclic else Q), L[-1]


def _circumradius(a, b, c):
    ab, bc, ca = np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c)
    cr = np.linalg.norm(np.cross(b - a, c - a))
    return ab * bc * ca / max(2 * cr, 1e-15)


def relax_bends(C, cyc, rmin, T=None, lift=0.0, iters=40):
    """smooth the centreline where its bend radius is below rmin (the inside of the sweep would fold) and push it
    back to >= lift above the surface. Returns (C, number of points still too tight)"""
    C = np.array(C, float); n = len(C)
    if n < 3: return C, 0
    rng = range(n) if cyc else range(1, n - 1)
    bad = []
    for _ in range(iters):
        bad = [i for i in rng if _circumradius(C[(i - 1) % n], C[i], C[(i + 1) % n]) < rmin]
        if not bad: break
        idx = set()
        for i in bad: idx.update(((i - 1) % n, i, (i + 1) % n))
        if not cyc: idx -= {0, n - 1}
        C2 = C.copy()
        for i in idx: C2[i] = 0.25 * C[(i - 1) % n] + 0.5 * C[i] + 0.25 * C[(i + 1) % n]
        if T is not None:
            for i in idx:
                s_, tri = T.nearest(C2[i]); nn = np.asarray(T.normal_at(s_, tri)); h = float(np.dot(C2[i] - np.asarray(s_), nn))
                if h < lift: C2[i] = C2[i] + nn * (lift - h)
        C = C2
    return C, len(bad)


def _trim_to_sphere(C, Nn, J, d, end):
    """cut the polyline where it enters the sphere (J, d) coming from the far side; end 0 = start, -1 = end"""
    if end == -1:
        C2, N2 = _trim_to_sphere(C[::-1], Nn[::-1], J, d, 0); return C2[::-1], N2[::-1]
    dist = np.linalg.norm(C - J, axis=1)
    out = np.nonzero(dist >= d)[0]
    if len(out) == 0: return C[:0], Nn[:0]
    i = int(out[0])
    if i == 0: return C, Nn
    a, b = C[i - 1], C[i]; da, db = dist[i - 1], dist[i]
    f = (d - da) / max(db - da, 1e-12); P = a + (b - a) * f
    rest = C[i:]; nrest = Nn[i:]
    if np.linalg.norm(rest[0] - P) < 0.35 * np.linalg.norm(b - a) and len(rest) > 2: rest = rest[1:]; nrest = nrest[1:]
    return np.vstack([P, rest]), np.vstack([Nn[i:i + 1], nrest])


def section_2d(o, k):
    if o['section'] == 'RIB':
        D = qf._dense_superellipse(o['rib_w'] / 2, o['rib_h'] / 2, 6.0)
    else:
        D = qf._dense_superellipse(o['radius'], o['radius'], 2.0)
    P, _ = qf.resample_quarters(D, k)
    return P


def frames(C, Nrm, cyclic):
    T = np.zeros_like(C)
    if cyclic: T = np.roll(C, -1, 0) - np.roll(C, 1, 0)
    else:
        T[1:-1] = C[2:] - C[:-2]; T[0] = C[1] - C[0]; T[-1] = C[-1] - C[-2]
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    U = Nrm - T * np.sum(Nrm * T, axis=1, keepdims=True)
    bad = np.linalg.norm(U, axis=1) < 1e-6
    U[bad] = np.cross(T[bad], np.array([1.0, 0, 0]))
    U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    S = np.cross(T, U)
    return T, U, S


class Builder:
    def __init__(self): self.V = []; self.F = []

    def shell(self, rings, cyclic, caps=True, cyclic_rings=False):
        """rings: list of (N,3) world rings. cyclic: join last to first (closed loop pipe). caps on open ends."""
        base = len(self.V); N = len(rings[0]); k = N // 4
        for r in rings: self.V += [tuple(p) for p in r]
        idx = lambda i, j: base + i * N + (j % N)
        nr = len(rings)
        for i in range(nr - (0 if cyclic else 1)):
            i2 = (i + 1) % nr
            for j in range(N): self.F.append((idx(i, j), idx(i, j + 1), idx(i2, j + 1), idx(i2, j)))
        if not cyclic and caps:
            for i in (0, nr - 1): self._cap(rings[i], [idx(i, j) for j in range(N)], k)

    def _cap(self, ring, ids, k):
        G = qf.coons_disc(np.asarray(ring), k); gi = {}
        for i in range(k + 1):
            for j in range(k + 1):
                r = qf.disc_index(i, j, k)
                if r is not None: gi[i, j] = ids[r]
                else: self.V.append(tuple(G[i, j])); gi[i, j] = len(self.V) - 1
        for i in range(k):
            for j in range(k): self.F.append((gi[i, j], gi[i + 1, j], gi[i + 1, j + 1], gi[i, j + 1]))

    def quad_sphere(self, C, r, n):
        """cube-sphere: 6 n x n quad grids (shared edges welded later)"""
        for ax in range(3):
            for sg in (-1, 1):
                g = np.linspace(-1, 1, n + 1); base = len(self.V)
                for a in g:
                    for b in g:
                        p = np.zeros(3); p[ax] = sg; p[(ax + 1) % 3] = a; p[(ax + 2) % 3] = b
                        self.V.append(tuple(np.asarray(C) + p / np.linalg.norm(p) * r))
                for i in range(n):
                    for j in range(n):
                        q = (base + i * (n + 1) + j, base + (i + 1) * (n + 1) + j, base + (i + 1) * (n + 1) + j + 1, base + i * (n + 1) + j + 1)
                        self.F.append(q if sg > 0 else q[::-1])


# ------------------------------------------------------------------------------------------------ v0.10 landing ends
def _unit(v):
    v = np.asarray(v, float); n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _ground(T, p, up, h_plane=None):
    """surface point and normal under p (no target: the plane through h_plane along up)"""
    if T is None:
        up = _unit(up); return (np.asarray(p, float) - up * float(np.dot(np.asarray(p) - h_plane, up))), up
    s_, tri = T.nearest(p); return np.asarray(s_), _unit(T.normal_at(s_, tri))


def _sec_unit(k, shape='ROUND', size=1.0):
    D = qf._dense_superellipse(size, size, 6.0 if shape == 'SQUARE' else 2.0)
    P, _ = qf.resample_quarters(D, k)
    return P


def landing_path(C, T, o, up, plane0):
    """smooth drop from the open end C[-1] (along the path tangent) down to the surface, ending along -normal.
    Returns (points (m,3), frame normals (m,3), foot dict or None, warning or None)"""
    r = o['radius']; p = np.asarray(C[-1], float); t = _unit(C[-1] - C[-2])
    s0, n0 = _ground(T, p, up, plane0)
    h0 = float(np.dot(p - s0, n0))
    foot = o.get('foot', 'NONE'); fr = 0.6 * r; th = o.get('foot_th', 0.006)
    h_top = th + fr if foot != 'NONE' else 0.5 * r
    warn = None
    if h0 - h_top < 1.4 * r:                      # too low to turn down above the surface: dive into it instead
        h_top = -(r + o.get('land_sink', 0.003)); foot = 'DIVE'
        if o.get('foot', 'NONE') != 'NONE': warn = "landing end too close to the surface for a foot (raise Offset / Rail Height): it dives into the surface"
    D = h0 - h_top
    tt = t - n0 * float(np.dot(t, n0)); tt = _unit(tt) if np.linalg.norm(tt) > 1e-6 else t
    reach = o.get('land_reach', 0.0) or 0.8 * D
    g0 = s0 + tt * reach
    sg, ng = _ground(T, g0, up, plane0)
    if T is not None and np.linalg.norm(sg - g0) > max(0.35 * reach, 2 * r):
        warn = "a landing end runs off the surface border (shorten the path or set Landing Reach)"
    G = sg + ng * h_top
    P0, P1, P2, P3 = p, p + t * (0.5523 * reach), G + ng * (0.5523 * D), G
    arc = 0.5 * (np.linalg.norm(P1 - P0) + np.linalg.norm(P2 - P1) + np.linalg.norm(P3 - P2) + np.linalg.norm(P3 - P0))
    m = max(8, int(math.ceil(arc / max(o['step'] * 0.6, 1e-4))))
    u = np.linspace(0, 1, m + 1)[1:, None]
    pts = (1 - u) ** 3 * P0 + 3 * (1 - u) ** 2 * u * P1 + 3 * (1 - u) * u ** 2 * P2 + u ** 3 * P3
    dt = 3 * (1 - u) ** 2 * (P1 - P0) + 6 * (1 - u) * u * (P2 - P1) + 3 * u ** 2 * (P3 - P2)
    dt /= np.maximum(np.linalg.norm(dt, axis=1, keepdims=True), 1e-12)
    s_ax = _unit(np.cross(t, n0))
    nrm = np.cross(s_ax, dt)                      # keeps the side axis of the sweep fixed through the bend
    return pts, nrm, dict(sg=sg, ng=ng, kind=foot, h_top=h_top, r=r, fr=fr, th=th), warn


def foot_rings(f, Sx, Ux, k, T, o, up, plane0):
    """rings after the last sweep ring of a landing (in the plane of the surface at the landing point): fillet, flange
    or plate top, side wall down to the surface (each point projected) and sunk; the shell's cap closes the last one"""
    kind = f['kind']; sg, ng, r, fr, th = f['sg'], f['ng'], f['r'], f['fr'], f['th']
    sink = o.get('land_sink', 0.003)
    if kind == 'DIVE': return []
    # same axes as the last sweep ring, flattened into the surface plane (keeps the ring order: no twist at either end)
    Uf = _unit(Ux - ng * float(np.dot(Ux, ng))); Sf = Sx - ng * float(np.dot(Sx, ng)); Sf = _unit(Sf - Uf * float(np.dot(Sf, Uf)))
    circ = _sec_unit(k)
    ring = lambda P2, h: sg + ng * h + np.outer(P2[:, 0], Sf) + np.outer(P2[:, 1], Uf)
    def down(R):
        out = []
        for q in R:
            s_, n_ = _ground(T, q, up, plane0); out.append(s_ - n_ * sink)
        return np.array(out)
    if kind == 'NONE':
        return [down(ring(circ * r, 0.0))]
    rings = []
    for a in (30.0, 60.0, 90.0):
        th_ = math.radians(a); rings.append(ring(circ * (r + fr * (1 - math.cos(th_))), th + fr * (1 - math.sin(th_))))
    R = max(o.get('foot_size', 2.2 * r), r + fr + 0.3 * r)
    outer = _sec_unit(k, 'SQUARE' if kind == 'PLATE' else 'ROUND', R)
    inner = circ * (r + fr)
    rings.append(ring(0.5 * (inner + outer), th))
    top = ring(outer, th); rings.append(top)
    # on a curved surface the flat foot would cut into the surface where it rises: lift those points so they keep
    # their height over the surface under them (the foot follows the surface; never lowered)
    hs = [th + fr * (1 - math.sin(math.radians(a))) for a in (30.0, 60.0, 90.0)] + [th, th]
    if T is not None:
        for R_, h_ in list(zip(rings, hs))[3:]:            # flange / plate top only (the fillet is too small to need it)
            for i_, q in enumerate(R_):
                s_, n_ = _ground(T, q, up, plane0); ha = float(np.dot(q - s_, n_))
                if ha < h_: R_[i_] = q + n_ * (h_ - ha)
    rings.append(down(top))
    return rings


def _mirror_paths(paths, plane):
    if plane is None: return paths
    o_, n_ = np.asarray(plane[0], float), _unit(plane[1]); out = list(paths)
    for P, cyc in paths:
        Q = [np.asarray(p) - 2 * float(np.dot(np.asarray(p) - o_, n_)) * n_ for p in P]
        out.append((Q[::-1], cyc))                 # reversed: keeps the winding of mirrored sweeps outward
    return out


def _surface_path(Q, T, o, lift, cyc, smooth_n=3):
    S = []; Nn = []
    for q in Q:
        s_, tri = T.nearest(q); S.append(s_); Nn.append(T.normal_at(s_, tri))
    S = np.array(S); Nn = np.array(Nn)
    for _ in range(smooth_n):
        Nn[1:-1] = (Nn[:-2] + 2 * Nn[1:-1] + Nn[2:]) / 4
        Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
    C = S + Nn * lift
    for _ in range(2):
        C2 = C.copy(); C2[1:-1] = (C[:-2] + 2 * C[1:-1] + C[2:]) / 4
        if cyc: C2[0] = (C[-1] + 2 * C[0] + C[1]) / 4; C2[-1] = (C[-2] + 2 * C[-1] + C[0]) / 4
        C = C2
    return S, Nn, C


def sweep_with_ends(B, C, Nn, cyc, sec, k, T, o, up, plane0, land=(False, False), info=None):
    """sweep C (frames from Nn); land=(start, end) turns those open ends down to the surface with the chosen foot"""
    feet = [None, None]
    if not cyc:
        for e in (1, 0):
            if not land[e]: continue
            CC = C if e == 1 else C[::-1]
            pts, nrm, f, w = landing_path(CC, T, o, up, plane0)
            if w and info is not None: info.setdefault('warnings', []).append(w)
            if e == 1: C = np.vstack([C, pts]); Nn = np.vstack([Nn, nrm])
            else: C = np.vstack([pts[::-1], C]); Nn = np.vstack([nrm[::-1], Nn])
            feet[e] = f
            if info is not None: info['landed_ends'] = info.get('landed_ends', 0) + 1; info['feet'] = info.get('feet', 0) + (f['kind'] in ('FLANGE', 'PLATE'))
    Tg, U, S = frames(C, Nn, cyc)
    rings = [C[i] + np.outer(sec[:, 0], S[i]) + np.outer(sec[:, 1], U[i]) for i in range(len(C))]
    if feet[1] is not None: rings += foot_rings(feet[1], S[-1], U[-1], k, T, o, up, plane0)
    if feet[0] is not None:
        fr_ = foot_rings(feet[0], S[0], U[0], k, T, o, up, plane0)
        rings = fr_[::-1] + rings
    B.shell(rings, cyc)
    return C, Nn, Tg, U, S


def _interp(cum, X, s_):
    i = int(np.clip(np.searchsorted(cum, s_) - 1, 0, len(X) - 2)); f = (s_ - cum[i]) / max(cum[i + 1] - cum[i], 1e-12)
    return X[i] + (X[i + 1] - X[i]) * f


def build_railing(B, paths, T, o, info, up, plane0):
    """railing along each path: top rail at Rail Height over the surface, mid rails, posts landing on the surface with
    feet, rail ends either on end posts or landing to the surface themselves"""
    k = int(o['k']); H = o['rail_height']; r = o['radius']
    rp = min(o.get('post_radius', 0.8 * r), 0.95 * r); rm = min(o.get('mid_radius', 0.6 * r), float(os.environ.get('QP_RMF', 0.95)) * rp)
    kp = k
    sec_top = _sec_unit(k) * r; sec_mid = _sec_unit(k) * rm; sec_post = _sec_unit(kp) * rp
    land_ends = o.get('rail_ends', 'POST') == 'LAND'
    info.update(rails=0, posts=0)
    for P, cyc in paths:
        Q, L = _resample(P, o['step'], cyc); info['length'] += L
        world = o.get('rail_up', 'WORLD') == 'WORLD'
        if T is not None:
            S, Nn, C = _surface_path(Q, T, o, H, cyc, smooth_n=8)
            if world:                                   # posts stand vertical: base points straight below the curve
                upv = Vector(tuple(_unit(up)))
                for i_, q in enumerate(Q):
                    hit = T.tree.ray_cast(Vector(tuple(q)) + upv * 0.001, -upv)
                    if hit[0] is not None: S[i_] = np.array(hit[0]); Nn[i_] = _unit(T.normal_at(S[i_], hit[2]))
        else:
            Nn = np.tile(_unit(up), (len(Q), 1)); S = np.asarray(Q, float).copy()
        Dn = np.tile(_unit(up), (len(S), 1)) if world else Nn      # rail height direction
        C = S + Dn * H
        for _ in range(6):                              # rails stay smooth over small bumps of the surface
            C2 = C.copy(); C2[1:-1] = (C[:-2] + 2 * C[1:-1] + C[2:]) / 4
            if cyc: C2[0] = (C[-1] + 2 * C[0] + C[1]) / 4; C2[-1] = (C[-2] + 2 * C[-1] + C[0]) / 4
            C = C2
        C, _ = relax_bends(C, cyc, 1.25 * r, None, H)
        seg = np.linalg.norm(np.diff(S, axis=0), axis=1); cum = np.r_[0, np.cumsum(seg)]; Lb = cum[-1]
        # posts along the base
        if cyc:
            n = o['post_count'] if o.get('post_mode', 'SPACING') == 'COUNT' else max(3, int(round(Lb / max(o['post_spacing'], 1e-3))))
            pos = [i * Lb / n for i in range(n)]
        elif land_ends:
            n = o['post_count'] if o.get('post_mode', 'SPACING') == 'COUNT' else max(0, int(round(Lb / max(o['post_spacing'], 1e-3))) - 1)
            pos = list(np.linspace(0, Lb, n + 2)[1:-1]) if n > 0 else []
        else:
            n = max(2, o['post_count']) if o.get('post_mode', 'SPACING') == 'COUNT' else max(2, int(round(Lb / max(o['post_spacing'], 1e-3))) + 1)
            pos = list(np.linspace(0, Lb, n))
        # top rail; v0.11: on end posts the rail runs on past the post by its radius + the post radius, so the post top
        # sits inside the rail (a T joint Union can stitch with quads instead of an L joint at the rail end)
        cp = dict(o, radius=r); C_ax = C.copy(); Cs, Ds = C, Dn
        if not cyc and not land_ends and o.get('rail_overhang', True):
            ov = r + rp; nx_ = max(2, int(math.ceil(ov / max(o['step'], 1e-4))))
            t0_ = _unit(C[0] - C[1]); t1_ = _unit(C[-1] - C[-2])
            a0 = np.array([C[0] + t0_ * ov * (q / nx_) for q in range(nx_, 0, -1)]); a1 = np.array([C[-1] + t1_ * ov * (q / nx_) for q in range(1, nx_ + 1)])
            Cs = np.vstack([a0, C, a1]); Ds = np.vstack([np.tile(Dn[0], (nx_, 1)), Dn, np.tile(Dn[-1], (nx_, 1))])
        Ct, Nt, Tt, Ut, St = sweep_with_ends(B, Cs, Ds, cyc, sec_top, k, T, cp, up, plane0, land=(land_ends and not cyc,) * 2, info=info)
        info['rails'] += 1
        # mid rails (heights H * j / (m + 1)); with landing ends they run on to the landing legs
        m = int(o.get('mid_rails', 0))
        for j in range(1, m + 1):
            h = H * j / (m + 1)
            # v0.11: mid rails follow the top rail's centre line (H - h below it), so they cross the posts (which stand
            # right under the top rail) through their axis: symmetric crossings Union can stitch with quads
            Cm = C_ax - Dn * (H - h)
            if land_ends and not cyc:
                ext = []
                for e in (0, 1):
                    CC = C if e == 1 else C[::-1]; SS = S if e == 1 else S[::-1]
                    pts, _, f, _ = landing_path(CC, T, cp, up, plane0)
                    hs = [float(np.dot(p_ - f['sg'], f['ng'])) for p_ in pts]
                    i_ = int(np.argmin([abs(x - h) for x in hs]))
                    tdir = _unit(CC[-1] - CC[-2]); d = float(np.dot(pts[i_] - CC[-1], tdir))
                    nstep = max(1, int(math.ceil(d / o['step'])))
                    add = []
                    for q in range(1, nstep + 1):
                        g = SS[-1] + tdir * (d * q / nstep)
                        if T is not None: sg_, ng_ = _ground(T, g, up, plane0)
                        else: sg_, ng_ = g, _unit(up)
                        add.append(sg_ + (_unit(up) if world else ng_) * h)
                    # v0.11: end exactly on the landing leg's centre line (a T joint inside the leg, not through it)
                    if add:
                        e_ = np.asarray(pts[i_], float); d0 = add[-1] - e_
                        add = [a + (-d0) * ((q + 1) / len(add)) for q, a in enumerate(add)]
                    ext.append(np.array(add))
                Cm = np.vstack([ext[0][::-1], Cm, ext[1]])
                Nm = np.vstack([np.tile(Dn[0], (len(ext[0]), 1)), Dn, np.tile(Dn[-1], (len(ext[1]), 1))])
            else:
                Nm = Dn
            Tg, U_, S_ = frames(Cm, Nm, cyc)
            ring = lambda P_, S1, U1: P_ + np.outer(sec_mid[:, 0], S1) + np.outer(sec_mid[:, 1], U1)
            off = len(ext[0]) if (land_ends and not cyc) else 0
            if o.get('mid_split', True) and pos:
                # v0.11: the mid rail is split at the posts - every piece ends on a post axis (inside the post), so each
                # post gets two T joints instead of one tube crossing it; Union stitches a piece at a time
                n_ = len(Cm)
                def at(xf):
                    i0 = int(math.floor(xf)) % n_; i1 = (i0 + 1) % n_; t_ = xf - math.floor(xf)
                    if not cyc and i0 >= n_ - 1: i0, i1, t_ = n_ - 1, n_ - 1, 0.0
                    P_ = Cm[i0] * (1 - t_) + Cm[i1] * t_
                    S1 = _unit(S_[i0] * (1 - t_) + S_[i1] * t_); U1 = U_[i0] * (1 - t_) + U_[i1] * t_
                    U1 = _unit(U1 - S1 * float(np.dot(U1, S1)))
                    return ring(P_, S1, U1)
                cuts = []
                for sp in pos:
                    i = int(np.clip(np.searchsorted(cum, sp) - 1, 0, len(S) - 2)); f_ = (sp - cum[i]) / max(cum[i + 1] - cum[i], 1e-12)
                    cuts.append(off + i + float(np.clip(f_, 0, 1)))
                cuts = sorted(cuts)
                if cyc: segs = [(cuts[q], cuts[(q + 1) % len(cuts)] + (n_ if q == len(cuts) - 1 else 0)) for q in range(len(cuts))]
                else: segs = [(0.0, cuts[0])] + [(cuts[q], cuts[q + 1]) for q in range(len(cuts) - 1)] + [(cuts[-1], float(n_ - 1))]
                def dx(x_):     # index step for a gap of 0.2 rp at x_ (the two caps inside a post must not weld)
                    i0 = int(math.floor(x_)) % n_; i1 = (i0 + 1) % n_ if (cyc or i0 < n_ - 1) else i0 - 1
                    return 0.2 * rp / max(float(np.linalg.norm(Cm[i1] - Cm[i0])), 1e-9)
                cutset = set(cuts)
                for a_, b_ in segs:
                    if a_ in cutset: a_ += dx(a_)
                    if (b_ - n_ if cyc and b_ >= n_ else b_) in cutset: b_ -= dx(b_)
                    if b_ - a_ < 0.3: continue
                    xs = [a_] + [float(x) for x in range(int(math.floor(a_)) + 1, int(math.ceil(b_)))] + [b_]
                    xs = [x for q, x in enumerate(xs) if q == 0 or x - xs[q - 1] > 0.25 or q == len(xs) - 1]
                    if len(xs) > 2 and xs[-1] - xs[-2] <= 0.25: xs.pop(-2)
                    B.shell([at(x) for x in xs], False)
                    info['rails'] += 1
            else:
                B.shell([ring(Cm[i], S_[i], U_[i]) for i in range(len(Cm))], cyc)
                info['rails'] += 1
        # posts: straight down from the top rail centre to the surface, foot at the bottom, top cap hidden in the rail
        tan = np.gradient(S, axis=0) if len(S) > 2 else np.tile(S[-1] - S[0], (len(S), 1))
        for sp in pos:
            sb = _interp(cum, S, sp); nb = _unit(_interp(cum, Nn, sp)); tb = _unit(_interp(cum, tan, sp))
            if T is not None and not world: sb, nb = _ground(T, sb, up, plane0)
            elif T is not None:
                upv = Vector(tuple(_unit(up))); hit = T.tree.ray_cast(Vector(tuple(sb + _unit(up) * H)), -upv)
                if hit[0] is not None: sb = np.array(hit[0]); nb = _unit(T.normal_at(sb, hit[2]))
                else: sb, nb = _ground(T, sb, up, plane0)
            # v0.11: the post stands right under the top rail's centre line and ends on it (not at H over its own base
            # point), so its top is inside the rail even where the rail was smoothed / relaxed away from the base path
            Cr = _interp(cum, C_ax, sp) if len(C_ax) == len(S) else sb + (_unit(up) if world else nb) * H
            if T is not None and world:
                upv = Vector(tuple(_unit(up))); hit = T.tree.ray_cast(Vector(tuple(Cr)), -upv)
                if hit[0] is not None and np.linalg.norm(np.array(hit[0]) - sb) < 0.5 * H: sb = np.array(hit[0]); nb = _unit(T.normal_at(sb, hit[2]))
            elif T is not None:
                co_, n_, i_, d_ = T.tree.find_nearest(Vector(tuple(Cr)))
                if co_ is not None:
                    sb2 = np.array(co_); nb2 = _unit(T.normal_at(sb2, i_))
                    if float(np.dot(Cr - sb2, nb2)) > 0.3 * H and np.linalg.norm(sb2 - sb) < 0.5 * H: sb, nb = sb2, nb2
            ax0 = _unit(up) if world else nb
            hh = float(np.dot(Cr - sb, ax0)); top = sb + ax0 * (hh if hh > 0.3 * H else H)
            f = dict(sg=sb, ng=nb, kind=o.get('foot', 'FLANGE'), h_top=0.0, r=rp, fr=0.6 * rp, th=o.get('foot_th', 0.006))
            h_bot = (f['th'] + f['fr']) if f['kind'] in ('FLANGE', 'PLATE') else 0.5 * rp
            P3 = sb + nb * h_bot
            axd = _unit(up) if world else nb
            Lp = float(np.dot(top - sb, axd))
            # v0.11: where mid rails cross the posts, post rows about as tall as the post faces are wide, so Union has
            # enough post faces around each crossing to stitch it with quads
            pstep = min(o['step'], 1.2 * 2 * math.pi * rp / (4 * kp)) if m > 0 else o['step']
            if world and float(np.dot(axd, nb)) < 0.9995:
                # vertical post: straight down, then a short smooth turn so it meets its foot along the surface normal
                hb = min(h_bot + max(4 * rp, 0.2 * H), 0.8 * H)
                P0 = sb + axd * hb; c_ = 0.45 * (hb - h_bot)
                nr = max(2, int(math.ceil(max(Lp - hb, 0.0) / pstep)))
                A = [top + (P0 - top) * (i / nr) for i in range(nr + 1)]
                mb = max(4, int(math.ceil((hb - h_bot) / (0.5 * o['step']))))
                P1, P2 = P0 - axd * c_, P3 + nb * c_
                for i in range(1, mb + 1):
                    u_ = i / mb
                    A.append((1 - u_) ** 3 * P0 + 3 * (1 - u_) ** 2 * u_ * P1 + 3 * (1 - u_) * u_ ** 2 * P2 + u_ ** 3 * P3)
                Cp = np.array(A)
            else:
                nr = max(2, int(math.ceil(max(Lp - h_bot, 0.0) / pstep)))
                Cp = np.array([top + (P3 - top) * (i / nr) for i in range(nr + 1)])
            ax_ = axd
            side = _unit(tb - ax_ * float(np.dot(tb, ax_))); Uo = np.cross(side, -ax_)
            Tg, U_, S_ = frames(Cp, np.tile(Uo, (len(Cp), 1)), False)
            rings = [Cp[i] + np.outer(sec_post[:, 0], S_[i]) + np.outer(sec_post[:, 1], U_[i]) for i in range(len(Cp))]
            rings += foot_rings(f, S_[-1], U_[-1], kp, T, dict(o, radius=rp), up, plane0)
            B.shell(rings, False)
            info['posts'] += 1; info['feet'] = info.get('feet', 0) + (f['kind'] in ('FLANGE', 'PLATE'))
    return info


def build_pipe(name, cob, target_T, o, coll=None, mesh=None):
    """returns (mesh, info). target_T = qp_surface.SurfaceTarget or None (follow the curve as drawn)"""
    t0 = __import__('time').perf_counter()
    paths, junctions = curve_graph(cob)
    paths = _mirror_paths(paths, o.get('mirror_plane'))
    if o.get('mirror_plane') is not None:
        o_, n_ = np.asarray(o['mirror_plane'][0]), _unit(o['mirror_plane'][1])
        junctions = list(junctions) + [np.asarray(j) - 2 * float(np.dot(np.asarray(j) - o_, n_)) * n_ for j in junctions]
    k = int(o['k']); sec = section_2d(o, k)
    up = np.array(o.get('up', (0.0, 0.0, 1.0)), float)
    if o.get('mode', 'PIPE') == 'RAILING':
        B = Builder(); info = dict(mode='RAILING', paths=len(paths), junctions=0, clamps=0, length=0.0)
        plane0 = np.asarray(paths[0][0][0], float) if paths else np.zeros(3)
        build_railing(B, paths, target_T if o['follow'] == 'SURFACE' else None, o, info, up, plane0)
        return _finish(name, B, info, mesh, t0)
    lift = o['offset'] + (o['rib_h'] / 2 - o['sink'] if o['section'] == 'RIB' else o['radius'])
    rj = (max(o['radius'], 0.5 * max(o['rib_w'], o['rib_h'])) * max(o['junction_scale'], 1.5)) if junctions and o['junctions'] else 0.0
    B = Builder(); info = dict(paths=len(paths), junctions=len(junctions) if o['junctions'] else 0, clamps=0, length=0.0)
    jpts = [np.asarray(j) for j in junctions]
    for P, cyc in paths:
        Q, L = _resample(P, o['step'], cyc); info['length'] += L
        if target_T is not None and o['follow'] == 'SURFACE':
            S = []; Nn = []
            for q in Q:
                s_, tri = target_T.nearest(q); S.append(s_); Nn.append(target_T.normal_at(s_, tri))
            S = np.array(S); Nn = np.array(Nn)
            for _ in range(3):               # smooth normals a little (faceted SubD levels)
                Nn[1:-1] = (Nn[:-2] + 2 * Nn[1:-1] + Nn[2:]) / 4
                Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
            C = S + Nn * lift
            for _ in range(2):
                C2 = C.copy(); C2[1:-1] = (C[:-2] + 2 * C[1:-1] + C[2:]) / 4
                if cyc: C2[0] = (C[-1] + 2 * C[0] + C[1]) / 4; C2[-1] = (C[-2] + 2 * C[-1] + C[0]) / 4
                C = C2
        else:
            C = np.asarray(Q); Nn = np.tile(np.array(o['up'], float), (len(C), 1))
        rs_ = o['radius'] if o['section'] != 'RIB' else 0.5 * max(o['rib_w'], o['rib_h'])
        C, tight = relax_bends(C, cyc, 1.25 * rs_, target_T if (target_T is not None and o['follow'] == 'SURFACE') else None, lift)
        if tight: info.setdefault('warnings', []).append(f"{tight} centreline point(s) still bend tighter than 1.25 x the radius")
        if target_T is not None and o['follow'] == 'SURFACE':
            Nn = np.array([target_T.normal_at(*target_T.nearest(c)) for c in C])
            for _ in range(3):
                Nn[1:-1] = (Nn[:-2] + 2 * Nn[1:-1] + Nn[2:]) / 4
                Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
        # trim the ends that run into a junction ball so they end on its surface
        if rj and not cyc:
            rs = o['radius'] if o['section'] != 'RIB' else 0.5 * max(o['rib_w'], o['rib_h'])
            dstop = math.sqrt(max(rj * rj - rs * rs, 0.0))
            for end in (0, -1):
                jd = [np.linalg.norm(C[end] - j) for j in jpts]
                if jd and min(jd) < 4 * rj + o['step'] + lift:
                    J = jpts[int(np.argmin(jd))]
                    if target_T is not None and o['follow'] == 'SURFACE':
                        s_, tri = target_T.nearest(J); J = np.asarray(s_) + target_T.normal_at(s_, tri) * lift
                    C, Nn = _trim_to_sphere(C, Nn, J, dstop, end)
        if len(C) < 2: continue
        ends = o.get('ends', 'CAP')
        land = [ends in ('LAND_BOTH', 'LAND_START'), ends in ('LAND_BOTH', 'LAND_END')]
        if o['section'] == 'RIB' and any(land):
            info.setdefault('warnings', []).append("landing ends are for round pipes (rib ends stay capped)"); land = [False, False]
        for e, idx_ in ((0, 0), (1, -1)):             # an end at a junction ball stays there
            if land[e] and rj and jpts and min(np.linalg.norm(C[idx_] - j) for j in jpts) < 4 * rj + o['step'] + lift: land[e] = False
        tgt_ = target_T if (target_T is not None and o['follow'] == 'SURFACE') else None
        plane0 = np.asarray(C[0], float) - up * lift
        sweep_with_ends(B, C, Nn, cyc, sec, k, tgt_, o, up, plane0, land=tuple(land), info=info)
        T, U, S = frames(C, Nn, cyc)                   # clamps stay on the path itself (not on the landing drops)
        # clamps: one closed shell per clamp - a ring around the pipe whose lower half widens into a saddle foot that
        # sits on the surface (annular cross-section swept over the clamp length: 4 x N quads)
        if o['clamp_every'] > 1e-4 and o['section'] != 'RIB':
            seg = np.linalg.norm(np.diff(C, axis=0), axis=1); cum = np.r_[0, np.cumsum(seg)]; Lc = cum[-1]
            pos = np.arange(o['clamp_every'] / 2, Lc - o['clamp_len'], o['clamp_every'])
            N = 4 * k; r_in = (o['radius'] + 0.0006) / math.cos(math.pi / N); r_out = r_in + o['clamp_th']; hl = o['clamp_len'] / 2
            ang = np.array([math.atan2(y, x) for x, y in section_2d(dict(o, section='PIPE', radius=1.0), k)])
            feet = o['feet'] and target_T is not None
            for sp in pos:
                rings = []
                a_, b_ = sp - hl, sp + hl; tol = 0.35 * min(o['step'], hl)
                ca_ = cum[np.argmin(np.abs(cum - a_))]; cb_ = cum[np.argmin(np.abs(cum - b_))]
                if abs(ca_ - a_) < tol and 0 < ca_ < Lc: a_ = ca_          # snap a clamp end onto a nearby sweep ring
                if abs(cb_ - b_) < tol and 0 < cb_ < Lc: b_ = cb_
                ss = [a_] + [x for x in cum if a_ + 1e-6 < x < b_ - 1e-6] + [b_]
                for s_ in ss:
                    i = int(np.clip(np.searchsorted(cum, s_) - 1, 0, len(C) - 2)); f = (s_ - cum[i]) / max(seg[i], 1e-12)
                    c = C[i] + (C[i + 1] - C[i]) * f; u = U[i] + (U[i + 1] - U[i]) * f; u /= np.linalg.norm(u)
                    dseg = (C[i + 1] - C[i]) / max(seg[i], 1e-12)
                    tilt = max(math.acos(min(1.0, abs(float(np.dot(T[i], dseg))))), math.acos(min(1.0, abs(float(np.dot(T[i + 1], dseg))))))
                    rr = r_in / max(math.cos(tilt), 0.5)       # the ring planes of the sweep are tilted against this segment
                    tn = T[i] * (1 - f) + T[i + 1] * f; tn /= np.linalg.norm(tn)   # ring plane blends like the sweep's
                    s2 = np.cross(tn, u); s2 /= np.linalg.norm(s2); u = np.cross(s2, tn)
                    inner = c + np.outer(rr * np.cos(ang), s2) + np.outer(rr * np.sin(ang), u)
                    outer = []
                    for a_ in ang:
                        ca, sa = math.cos(a_), math.sin(a_)
                        if feet and sa < 0:
                            x = (rr + o['clamp_th']) * math.copysign(abs(ca) ** (1 / 3), ca)
                            q = c + s2 * x - u * lift
                            sp_, tri = target_T.nearest(q); nn = np.asarray(target_T.normal_at(sp_, tri))
                            D = max(float(np.dot(c - (np.asarray(sp_) - nn * o.get('foot_sink', 0.002)), u)), rr + o['clamp_th'])
                            outer.append(c + s2 * x - u * (D * abs(sa) ** (1 / 3)))
                        else:
                            outer.append(c + s2 * ((rr + o['clamp_th']) * ca) + u * ((rr + o['clamp_th']) * sa))
                    rings.append((inner, np.array(outer)))
                B.shell([r_[0] for r_ in rings] + [r_[1] for r_ in rings[::-1]], True)
                info['clamps'] += 1
    if rj:
        for J in jpts:
            if target_T is not None and o['follow'] == 'SURFACE':
                s_, tri = target_T.nearest(J); J = np.asarray(s_) + target_T.normal_at(s_, tri) * lift
            nb = max(3, k // 2); B.quad_sphere(J, rj / math.cos(0.5 * math.pi / (2 * nb)), nb)
    return _finish(name, B, info, mesh, t0)


def _finish(name, B, info, mesh, t0):
    me = mesh or bpy.data.meshes.new(name)
    me.clear_geometry()
    me.from_pydata(B.V, [], B.F)
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces: f.smooth = True
    bm.to_mesh(me); bm.free(); me.update()
    if not me.materials:
        m = bpy.data.materials.get("QP_Pipe") or bpy.data.materials.new("QP_Pipe"); me.materials.append(m)
    info['ms'] = round((__import__('time').perf_counter() - t0) * 1000, 1); info['faces'] = len(me.polygons)
    info['length'] = round(info['length'], 4)
    return me, info
