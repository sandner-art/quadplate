# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Dan Sandner (https://github.com/sandner-art/quadplate)
"""v0.12 Panel Lines: the edges of the control shape (cage) as panel divisions, on subdivided and plain meshes.

Lines        - cage edges marked as panel lines (edge attribute qp_line, and optionally seams, sharp edges, creases,
               material borders, face angle). On the evaluated surface a cage edge is where two neighbouring faces carry
               different qp_cage_face values, so the same code serves every SubD level; without subdivision (same edge
               count) the cage edge indices are used directly.
Regions      - the faces between the lines (flood fill across non-line edges). A line that ends inside a region
               ("dangling") stays inside its region and becomes a slit / groove that runs out at its tip.
Fans         - around every vertex on a line the face corners are split into fans between line / border edges. Every
               fan gets its own copy of the vertex, slid into its fan by the profile offset (mitred at corners, along the
               border at the mesh border, away from the tip at a line end). The interior faces keep their topology, so a
               region can have any shape, poles and holes: the profile lives in rim rings only.
Output       - PLATES: one closed shell per region (top, bevel / wall rings, bottom), all quads when the surface is.
               SKIN: one connected surface, the regions joined by grooves (U or V) with a floor row along every line; a
               junction of n lines is one floor vertex of valence 2n, still all quads.
check()      - validity of the result: quads only, no degenerate / folded / non-convex quads, manifold, consistent
               winding, closed shells with positive volume, no self-intersections.
"""
import math, time
import numpy as np
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree


class LinesError(ValueError):
    pass


DEFAULTS = dict(mode='PLATES', gap=0.004, height=0.006, bevel=0.002, bevel_segments=1, sink=0.001, closed=True,
                support=0.0, depth=0.003, groove='U', lift=0.0, thickness=0.0, rings=0, ring_step=0.0, outline='CAGE', roundness=1.0, relax=True, concave_clear=True, repair=True)
PART_TOP, PART_RIM, PART_BOTTOM, PART_FLOOR = 0, 1, 2, 3


# ------------------------------------------------------------------------------------------------ surface helpers
def simple_subdivide(bm, line, tags):
    """every face -> one quad per corner (edge midpoints + face centre); the shape does not change. A surface with
    triangles / n-gons becomes all quads. line: set of edge indices; tags: per-face values. -> (bm2, line2, tags2)"""
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    bm.verts.index_update(); bm.edges.index_update(); bm.faces.index_update()
    nb = bmesh.new()
    V = [nb.verts.new(v.co) for v in bm.verts]
    E = [nb.verts.new((e.verts[0].co + e.verts[1].co) * 0.5) for e in bm.edges]
    tags2 = []
    for f in bm.faces:
        c = nb.verts.new(f.calc_center_median())
        for l in f.loops:
            nb.faces.new((V[l.vert.index], E[l.edge.index], c, E[l.link_loop_prev.edge.index])); tags2.append(tags[f.index])
    nb.verts.index_update(); nb.edges.index_update(); nb.faces.index_update(); nb.normal_update()
    line2 = set()
    for ei in line:
        e = bm.edges[ei]
        for v in e.verts:
            h = nb.edges.get((V[v.index], E[ei]))
            if h is not None: line2.add(h.index)
    return nb, line2, tags2


def _even_dir(normals, fallback):
    """direction D with D . n = 1 for every face normal n (smallest such vector): moving by z * D puts a point z above
    every face plane at once (even thickness over hard edges; on a smooth surface D is the normal)"""
    if all(fallback.dot(n) > 0.9994 for n in normals): return fallback.copy()
    A = np.array([tuple(n) for n in normals], np.float64)
    try: D = np.linalg.pinv(A, rcond=0.08) @ np.ones(len(A))
    except Exception: return fallback.copy()
    L = float(np.linalg.norm(D))
    if not np.isfinite(L) or L < 0.5: return fallback.copy()
    if L > 2.5: D *= 2.5 / L
    return Vector(D)


def _profile(o):
    """[(inset from the line, height)] from the region faces' border (index 0) outwards / downwards"""
    g2 = max(0.0, o['gap']) * 0.5; sup = max(0.0, o.get('support', 0.0))
    if o['mode'] == 'PLATES':
        h = o['height']
        if h <= 1e-6: raise LinesError("Height must be above 0 for plates (use Skin for grooves)")
        b = min(max(0.0, o['bevel']), 0.9 * h); n = max(1, int(o.get('bevel_segments', 1)))
        up = [(g2, -max(0.0, o.get('sink', 0.0)))]                  # base loop, then upwards
        if b > 1e-7:
            if sup > 0 and h - b - sup > 0.15 * h: up.append((g2, h - b - sup))
            up.append((g2, h - b))
            for k in range(1, n + 1):
                a = 0.5 * math.pi * k / n; up.append((g2 + b * (1 - math.cos(a)), h - b + b * math.sin(a)))
        else:
            if sup > 0 and h - sup > 0.15 * h: up.append((g2, h - sup))
            up.append((g2, h))
        if sup > 0: up.append((up[-1][0] + sup, h))
        return up[::-1]
    lift = max(0.0, o.get('lift', 0.0)); g = max(0.0, o.get('depth', 0.0))
    if g + lift <= 1e-6: raise LinesError("Skin needs a groove Depth or a Lift above 0")
    u_shape = o.get('groove', 'U') == 'U'
    b = min(max(0.0, o['bevel']), 0.8 * (g + lift)) if u_shape else max(0.0, o['bevel'])
    pr = []
    if sup > 0: pr.append((g2 + b + sup, lift))
    pr.append((g2 + b, lift))
    if b > 1e-7: pr.append((g2, lift - b))
    if u_shape and g2 > 1e-7: pr.append((g2, -g))
    if not u_shape and b <= 1e-7 and g2 <= 1e-7: raise LinesError("a V groove needs a Gap or a Bevel above 0")
    return pr


def _build(bm, line, opts=None, face_ok=None, mats=None):
    """bm: the surface (local coordinates, consistent face normals, manifold). line: set of edge indices that are panel
    lines. face_ok: PLATES only - build just the regions that contain one of these face indices. mats: per-face material
    index. -> dict(verts (n, 3) float array, faces [tuples], region [...], part [...], mat [...], report {...})"""
    T0 = time.perf_counter()
    o = dict(DEFAULTS); o.update(opts or {})
    plates = o['mode'] == 'PLATES'
    prof = _profile(o); K = len(prof) - 1
    g2 = max(0.0, o['gap']) * 0.5
    kite = (not plates) and prof[K][1] <= -o['depth'] + 1e-9 and prof[K][0] > 1e-7      # the last loop is the foot of a U wall
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    bm.verts.index_update(); bm.edges.index_update(); bm.faces.index_update(); bm.normal_update()
    nf = len(bm.faces)
    if nf == 0: raise LinesError("the surface has no faces")
    delim = {}
    for e in bm.edges:
        n = len(e.link_faces)
        if n > 2: raise LinesError(f"non-manifold edge {e.index} (more than 2 faces): clean the mesh first")
        if n == 1: delim[e.index] = 'B'
        elif n == 2 and e.index in line: delim[e.index] = 'L'
    def _flood():
        reg_ = [-1] * nf; n_ = 0
        for f0 in bm.faces:
            if reg_[f0.index] != -1: continue
            reg_[f0.index] = n_; st = [f0]
            while st:
                f = st.pop()
                for e in f.edges:
                    if e.index in delim: continue
                    for g in e.link_faces:
                        if reg_[g.index] == -1: reg_[g.index] = n_; st.append(g)
            n_ += 1
        return reg_, n_
    # ---- rings: concentric bands inside a region (rows of faces counted from its border), each a region of its own
    rings = max(0, int(o.get('rings', 0))); band = None; rings_made = 0
    if rings > 0:
        reg0, n0 = _flood()
        use0 = set(range(n0)) if face_ok is None else {reg0[i] for i in face_ok if 0 <= i < nf}
        row = [-1] * nf; front = []
        for f in bm.faces:
            if reg0[f.index] in use0 and any(e.index in delim for e in f.edges): row[f.index] = 0; front.append(f)
        while front:
            nxt = []
            for f in front:
                for e in f.edges:
                    if e.index in delim: continue
                    for g in e.link_faces:
                        if row[g.index] == -1 and reg0[g.index] in use0: row[g.index] = row[f.index] + 1; nxt.append(g)
            front = nxt
        rmax = {}
        for i in range(nf):
            if row[i] >= 0: rmax[reg0[i]] = max(rmax.get(reg0[i], 0), row[i] + 1)
        cuts = {r: sorted({int(round(k * R / (rings + 1.0))) for k in range(1, rings + 1)} - {0, R}) for r, R in rmax.items()}
        band = [0] * nf
        for i in range(nf):
            if row[i] >= 0: band[i] = sum(1 for c in cuts[reg0[i]] if row[i] >= c)
        for e in bm.edges:
            if e.index in delim or len(e.link_faces) != 2: continue
            a_, b_ = e.link_faces[0].index, e.link_faces[1].index
            if row[a_] >= 0 and row[b_] >= 0 and reg0[a_] == reg0[b_] and band[a_] != band[b_]: delim[e.index] = 'L'
        rings_made = max((len(c) for c in cuts.values()), default=0)
        if face_ok is not None: face_ok = {i for i in range(nf) if reg0[i] in use0}
    # a line end inside a region ("tip"): the vertex has one line edge and is not on the mesh border
    def _tips():
        deg = {}; brd = set()
        for ei, k in delim.items():
            for v in bm.edges[ei].verts:
                if k == 'L': deg[v.index] = deg.get(v.index, 0) + 1
                else: brd.add(v.index)
        return {vi for vi, n in deg.items() if n == 1 and vi not in brd}, deg
    tips, ldeg = _tips(); ignored = 0
    for ei in [ei for ei, k in delim.items() if k == 'L']:
        e = bm.edges[ei]; a_, b_ = e.verts
        short = a_.index in tips and b_.index in tips                       # a single loose edge: no room for a slit
        if not short and not plates:                                        # skin: two loose edges cannot hold a floor
            for t_, m_ in ((a_, b_), (b_, a_)):
                if t_.index in tips and ldeg.get(m_.index) == 2 and all(x.other_vert(m_).index in tips for x in m_.link_edges if delim.get(x.index) == 'L'):
                    short = True
                # U groove: one loose edge standing on the mesh border has no room for the end quad either
                if kite and t_.index in tips and ldeg.get(m_.index) == 1 and any(delim.get(x.index) == 'B' for x in m_.link_edges): short = True
        if short: del delim[ei]; ignored += 1
    if ignored: tips, ldeg = _tips()
    n_line = sum(1 for k in delim.values() if k == 'L')
    if n_line == 0:
        if ignored: raise LinesError(f"only {ignored} loose line edge(s): a line must be at least 2 edges long, or reach another line or the mesh border")
        raise LinesError("no panel lines on the surface: mark cage edges (Mark Lines) or switch on a line source")

    # ---- outline shape: the line vertices slide on the surface so that a line gets a smoother or an exact round shape
    # (the topology does not change; a vertex moves at most 0.45 of its shortest edge, the next row follows by half)
    outline = o.get('outline', 'CAGE'); amt = max(0.0, min(1.0, float(o.get('roundness', 1.0)))); out_info = dict(loops=0, moved=0, clamped=0, max_move=0.0)
    if opts is not None and opts.get('_orig_co'):
        for vi, co in opts['_orig_co'].items(): bm.verts[vi].co = co
        opts['_orig_co'] = {}; bm.normal_update()
    if outline != 'CAGE' and amt > 0.0:
        tree0 = BVHTree.FromBMesh(bm, epsilon=0.0)
        ladj = {}
        for ei, k in delim.items():
            if k != 'L': continue
            a_, b_ = bm.edges[ei].verts; ladj.setdefault(a_.index, []).append(b_.index); ladj.setdefault(b_.index, []).append(a_.index)
        brd_v = {v.index for ei, k in delim.items() if k == 'B' for v in bm.edges[ei].verts}
        target = {}; axis_of = {}
        if outline == 'SMOOTH':
            pos = {vi: np.array(bm.verts[vi].co) for vi in ladj}
            free = [vi for vi, nb in ladj.items() if len(nb) == 2 and vi not in brd_v]
            for _ in range(12):
                new = {vi: 0.5 * pos[vi] + 0.25 * (pos[ladj[vi][0]] + pos[ladj[vi][1]]) for vi in free}
                pos.update(new)
            target = {vi: pos[vi] for vi in free}; out_info['loops'] = 1 if free else 0
        else:
            seen_v = set()
            for v0 in sorted(ladj):
                if v0 in seen_v: continue
                comp_ = []; st = [v0]; seen_v.add(v0)
                while st:
                    a_ = st.pop(); comp_.append(a_)
                    for b_ in ladj[a_]:
                        if b_ not in seen_v: seen_v.add(b_); st.append(b_)
                if len(comp_) < 6 or any(len(ladj[a_]) != 2 or a_ in brd_v for a_ in comp_): continue      # closed simple loops only
                Pc = np.array([tuple(bm.verts[a_].co) for a_ in comp_]); c_ = Pc.mean(0)
                _, _, Vt = np.linalg.svd(Pc - c_); u_, w_ = Vt[0], Vt[1]
                x_ = (Pc - c_) @ u_; y_ = (Pc - c_) @ w_
                cx_ = 0.5 * (x_.min() + x_.max()); cy_ = 0.5 * (y_.min() + y_.max())       # centre of the extent, not of the
                c_ = c_ + u_ * cx_ + w_ * cy_; x_ = x_ - cx_; y_ = y_ - cy_                # vertices (they are not evenly spaced)
                if outline == 'CIRCLE': ra = rb = float(np.hypot(x_, y_).mean())
                else:
                    AB, *_ = np.linalg.lstsq(np.c_[x_ ** 2, y_ ** 2], np.ones(len(x_)), rcond=None)       # x^2 / a^2 + y^2 / b^2 = 1
                    if AB[0] <= 0 or AB[1] <= 0: ra = float(np.abs(x_).max()); rb = float(np.abs(y_).max())
                    else: ra = float(1.0 / np.sqrt(AB[0])); rb = float(1.0 / np.sqrt(AB[1]))
                if ra < 1e-9 or rb < 1e-9: continue
                th = np.arctan2(y_ / rb, x_ / ra); h_ = (Pc - c_) @ Vt[2]
                Tg = c_ + np.outer(ra * np.cos(th), u_) + np.outer(rb * np.sin(th), w_) + np.outer(h_, Vt[2])
                for a_, t_ in zip(comp_, Tg): target[a_] = t_; axis_of[a_] = Vector(Vt[2])
                out_info['loops'] += 1
        if target:
            # warp in small steps: the line vertices go towards their place, at most 0.45 of an edge per step, and the
            # rows around them (8 rings) relax on the surface after every step, so big moves do not fold the faces
            goal = {}
            for vi, t_ in target.items():
                g_ = bm.verts[vi].co + (Vector(t_) - bm.verts[vi].co) * amt; loc = None; ax_ = axis_of.get(vi)
                if ax_ is not None:                 # a round loop is round seen along its axis: drop the point onto the surface along it
                    hits = [h for h in (tree0.ray_cast(g_, ax_)[0], tree0.ray_cast(g_, -ax_)[0]) if h is not None]
                    if hits: loc = min(hits, key=lambda h: (h - g_).length)
                if loc is None: loc = tree0.find_nearest(g_)[0]
                goal[vi] = loc if loc is not None else g_
            near = {}; front = list(ladj)
            for ring_ in range(1, 9):
                nxt = []
                for a_ in front:
                    for e in bm.verts[a_].link_edges:
                        w = e.other_vert(bm.verts[a_]).index
                        if w not in near and w not in ladj and w not in brd_v: near[w] = ring_; nxt.append(w)
                front = nxt
            nb_of = {vi: [e.other_vert(bm.verts[vi]).index for e in bm.verts[vi].link_edges] for vi in near}
            orig = {vi: bm.verts[vi].co.copy() for vi in list(goal) + list(near)}
            tol = 1e-5 * max(1e-9, max((g_ - orig[vi]).length for vi, g_ in goal.items()) or 1.0)
            for step_ in range(60):
                left = 0
                for vi, g_ in goal.items():
                    v = bm.verts[vi]; d_ = g_ - v.co
                    if d_.length <= tol: continue
                    ls_ = [e.calc_length() for e in v.link_edges]; lim = 0.4 * sum(ls_) / len(ls_)
                    if d_.length > lim: d_ *= lim / d_.length; left += 1
                    loc = tree0.find_nearest(v.co + d_)[0]
                    if loc is not None: v.co = loc
                for _ in range(5):
                    newp = {}
                    for vi, nb in nb_of.items():
                        acc = Vector((0, 0, 0))
                        for w in nb: acc += bm.verts[w].co
                        loc = tree0.find_nearest(acc / len(nb))[0]
                        if loc is not None: newp[vi] = loc
                    for vi, p_ in newp.items(): bm.verts[vi].co = p_
                if left == 0: break
            out_info['clamped'] = left; out_info['steps'] = step_ + 1
            out_info['moved'] = sum(1 for vi in goal if (bm.verts[vi].co - orig[vi]).length > 1e-9)
            out_info['max_move'] = max((bm.verts[vi].co - orig[vi]).length for vi in goal)
            if opts is not None: opts['_orig_co'] = orig
            bm.normal_update()
    # ---- regions
    reg, nreg = _flood()
    step = float(o.get('ring_step', 0.0)); dzr = {}
    if band is not None and step != 0.0:
        for i in range(nf):
            if band[i]: dzr[reg[i]] = band[i] * step
    if plates: dzr = {r: max(v, -0.75 * o['height']) for r, v in dzr.items()}       # a ring never goes below a quarter of the height
    lift0 = max(0.0, o.get('lift', 0.0))
    low = min([lift0 + v for v in dzr.values()] + [lift0])                           # skin: the lowest region top
    _dv = {}

    def depth_at(v):
        """skin: how far the groove floor is under the surface at this vertex (deeper where a region is sunk)"""
        d_ = _dv.get(v.index)
        if d_ is None:
            m = min([lift0 + dzr.get(reg[f.index], 0.0) for f in v.link_faces] + [0.0])
            d_ = _dv[v.index] = o['depth'] + max(0.0, -m)
        return d_

    def zk(c, k):
        z = prof[k][1]
        if plates: return z + (dzr.get(c['reg'], 0.0) if k < K else 0.0)
        if kite and k == K: return -depth_at(c['v'])
        return z + dzr.get(c['reg'], 0.0)
    dang = {ei for ei, k in delim.items() if k == 'L' and reg[bm.edges[ei].link_faces[0].index] == reg[bm.edges[ei].link_faces[1].index]}
    dangling = len(dang)
    use = set(range(nreg)) if (not plates or face_ok is None) else {reg[i] for i in face_ok if 0 <= i < nf}
    if not use: raise LinesError("no region under the selection")

    # ---- line edges: extra clearance at concave lines so that raised neighbours do not run into each other
    # and at convex lines so that what goes below the surface (sink, groove walls) does not cross under the edge
    conc = {}; conv = {}
    if o.get('concave_clear', True):
        for ei, k in delim.items():
            if k != 'L': continue
            f1, f2 = bm.edges[ei].link_faces
            c = max(-1.0, min(1.0, f1.normal.dot(f2.normal))); phi = math.acos(c)
            if phi > math.radians(5):
                (conc if (f2.calc_center_median() - f1.calc_center_median()).dot(f1.normal) > 0 else conv)[ei] = min(3.0, math.tan(phi * 0.5))

    def off(ei, d, z):
        if delim[ei] == 'L': return d + conc.get(ei, 0.0) * max(z, 0.0) + conv.get(ei, 0.0) * max(-z, 0.0)
        return max(0.0, d - g2) if plates else 0.0          # mesh border: no half gap, only the profile's own inset

    # ---- fans: one vertex copy per fan of face corners between delimiter edges
    corner = {}; copies = []; clamped = 0; min_scale = 1.0
    relax = bool(o.get('relax', True))
    for v in bm.verts:
        loops = list(v.link_loops)
        if not loops: continue
        seen = set(); groups = []

        def nxt(l):
            end = l.link_loop_prev
            if end.edge.index in delim: return None
            r = end.link_loop_radial_next
            if r is end: return None
            if r.vert is not v: raise LinesError("face normals are not consistent: Recalculate Outside (Shift+N) on the target first")
            return r
        for l0 in loops:
            if l0.edge.index not in delim: continue
            fl = []; l = l0
            while l is not None and l not in seen:
                seen.add(l); fl.append(l); l = nxt(l)
            groups.append((True, fl))
        for l0 in loops:                                     # corners not reached from a delimiter: a closed fan
            if l0 in seen: continue
            fl = []; l = l0
            while l is not None and l not in seen:
                seen.add(l); fl.append(l); l = nxt(l)
            groups.append((False, fl))
        tot = sum(l.calc_angle() for l in loops) or 1.0
        on_border = any(delim.get(e.index) == 'B' for e in v.link_edges)
        for is_fan, fl in groups:
            N = Vector((0, 0, 0)); ang = 0.0; lmin = 1e30
            for l in fl:
                a = l.calc_angle(); a = a if a == a else 0.0
                N += l.face.normal * max(a, 1e-6); ang += a
                for e in (l.edge, l.link_loop_prev.edge): lmin = min(lmin, e.calc_length())
            if N.length < 1e-12: N = v.normal.copy()
            N.normalize()
            c = dict(v=v, fan=is_fan, N=N, D=_even_dir([l.face.normal for l in fl], N), reg=reg[fl[0].face.index], scale=1.0, loops=fl)
            if is_fan:
                ea = fl[0].edge; eb = fl[-1].link_loop_prev.edge
                ta = ea.other_vert(v).co - v.co; tb = eb.other_vert(v).co - v.co
                ta -= N * ta.dot(N); tb -= N * tb.dot(N)
                if ta.length < 1e-12 or tb.length < 1e-12: ta = ea.other_vert(v).co - v.co; tb = eb.other_vert(v).co - v.co
                ta.normalize(); tb.normalize()
                na = N.cross(ta); nb_ = tb.cross(N)
                ang_n = ang if on_border else ang * 2 * math.pi / tot
                if ta.dot(tb) > 0.9 and ang_n > math.pi:            # the fan wraps (almost) all round: the end of a line
                    d_ = -(ta + tb); d_ = d_.normalized() if d_.length > 1e-9 else -ta
                    M0 = d_ * 0.5; M1 = d_ * 0.5
                else:
                    u = ta; w = N.cross(ta)
                    A = np.array([[na.dot(u), na.dot(w)], [nb_.dot(u), nb_.dot(w)]])
                    if abs(np.linalg.det(A)) < 0.05:                # straight through: move across the line
                        m = na + nb_; m = m.normalized() if m.length > 1e-9 else na
                        M0 = m * 0.5; M1 = m * 0.5
                    else:
                        Ai = np.linalg.inv(A)
                        M0 = u * float(Ai[0, 0]) + w * float(Ai[1, 0]); M1 = u * float(Ai[0, 1]) + w * float(Ai[1, 1])
                c.update(ea=ea.index, eb=eb.index, M0=M0, M1=M1)
            cid = len(copies); copies.append(c)
            for l in fl: corner[(l.face.index, v.index)] = cid
    # how far a copy may slide: 0.8 of the nearest edge when the far end gives way (interior vertex, or along the
    # border), 0.45 when the far end is another border coming the other way (a narrow strip)
    free = 0.8 if relax else 0.45
    for c in copies:
        if not c['fan']: continue
        v = c['v']; M0 = c['M0']; M1 = c['M1']; lim_g = 1e30
        for l in c['loops']:
            fi = l.face.index
            for e in (l.edge, l.link_loop_prev.edge):
                w = e.other_vert(v)
                fac = 0.8 if e.index in delim else (0.45 if copies[corner[(fi, w.index)]]['fan'] else free)
                lim_g = min(lim_g, fac * e.calc_length())
            if len(l.face.verts) == 4:
                w = l.link_loop_next.link_loop_next.vert
                if copies[corner[(fi, w.index)]]['fan']: lim_g = min(lim_g, 0.45 * (w.co - v.co).length)
        xm = 0.0; dm = 1e-9
        for d_, z_ in prof:
            da = off(c['ea'], d_, z_); db = off(c['eb'], d_, z_)
            xm = max(xm, (M0 * da + M1 * db).length); dm = max(dm, da, db)
        lim = min(lim_g, 3.0 * dm)
        if xm > lim:
            c['scale'] = lim / xm
            if xm > 1.02 * lim_g: clamped += 1; min_scale = min(min_scale, c['scale'])

    tree = BVHTree.FromBMesh(bm, epsilon=0.0)
    src_isect = sum(1 for a_, b_ in tree.overlap(tree) if a_ < b_ and not (set(bm.faces[a_].verts) & set(bm.faces[b_].verts)))
    z_top = prof[0][1]; z_bot = prof[-1][1]; closed = plates and bool(o.get('closed', True))
    thick = 0.0 if plates else max(0.0, o.get('thickness', 0.0))
    if thick > 0.0 and thick < (o['depth'] + max(0.0, -low)) * 1.2 + 1e-6: raise LinesError("Shell Thickness must be more than 1.2 x the groove Depth (plus the deepest sunk ring)")

    def proj(p):
        loc = tree.find_nearest(p)[0]
        return loc if loc is not None else p

    def emit():
        # ---- interior vertices next to the border give way a little (two rings), then go back onto the surface
        d0_, z0_ = prof[0]
        x0s = {cid: (c['M0'] * off(c['ea'], d0_, z0_) + c['M1'] * off(c['eb'], d0_, z0_)) * c['scale'] for cid, c in enumerate(copies) if c['fan']}
        disp = {}
        if relax:
            def spread(src, fac):
                out = {}
                for cid, c in enumerate(copies):
                    if c['fan'] or cid in src[1]: continue
                    v = c['v']; s = Vector((0, 0, 0)); mx = 0.0
                    for e in v.link_edges:
                        w = e.other_vert(v); cw = corner.get((e.link_faces[0].index, w.index))
                        if cw is None: continue
                        x = src[0](cw)
                        if x is not None: s += x; mx = max(mx, x.length)
                    if mx > 0.0:
                        if s.length > mx: s *= mx / s.length
                        out[cid] = s * fac
                return out
            r1 = spread((lambda cw: x0s.get(cw), {}), 0.45)
            r2 = spread((lambda cw: r1.get(cw), r1), 0.33)
            disp.update(r1); disp.update(r2)

        # ---- output
        verts = []; recipe = []; vid = {}; faces = []; f_reg = []; f_part = []; f_mat = []; f_cid = []; f_src = []

        def vfan(cid, k):
            key = (cid, k); i = vid.get(key)
            if i is None:
                c = copies[cid]; d = prof[k][0]; z = zk(c, k)
                x = (c['M0'] * off(c['ea'], d, z) + c['M1'] * off(c['eb'], d, z)) * c['scale']
                # skin, below the surface: one direction per source vertex, so the two walls of a groove stay parallel however deep
                Dz = d_all(c['v']) if (z < 0.0 and not plates) else c['D']
                i = vid[key] = len(verts); verts.append(proj(c['v'].co + x) + Dz * z); recipe.append((0, cid, k))
            return i

        def vint(cid, z, tag):
            key = (cid, tag); i = vid.get(key)
            if i is None:
                c = copies[cid]; x = disp.get(cid)
                base = proj(c['v'].co + x) if x is not None else c['v'].co
                i = vid[key] = len(verts); verts.append(base + c['D'] * z); recipe.append((1, cid, base))
            return i

        d_floor = max(prof[K][0], prof[0][0]); _dall = {}

        def d_all(v):
            D = _dall.get(v.index)
            if D is None:
                N = v.normal if v.normal.length > 1e-9 else Vector((0, 0, 1))
                D = _dall[v.index] = _even_dir([f.normal for f in v.link_faces], N)
            return D

        def vfloor(v):
            key = ('f', v.index); i = vid.get(key)
            if i is None:
                D = d_all(v); base = v.co
                le = [e for e in v.link_edges if delim.get(e.index) == 'L']
                if kite and len(le) == 2:           # next to a line end: the floor vertex steps back from the end, square to
                    tp = [e for e in le if e.other_vert(v).index in tips]        # the two wall feet, so that the end quad is convex
                    if len(tp) == 1:
                        tipv = tp[0].other_vert(v); fa_, fb_ = tp[0].link_faces
                        ca = copies[corner[(fa_.index, v.index)]]; cb = copies[corner[(fb_.index, v.index)]]
                        dK, zK = prof[K]
                        xa = (ca['M0'] * off(ca['ea'], dK, zK) + ca['M1'] * off(ca['eb'], dK, zK)) * ca['scale']
                        xb = (cb['M0'] * off(cb['ea'], dK, zK) + cb['M1'] * off(cb['eb'], dK, zK)) * cb['scale']
                        w = xb - xa; Nv = v.normal if v.normal.length > 1e-9 else D
                        n_ = Nv.cross(w)
                        if n_.length > 1e-12:
                            n_.normalize()
                            if n_.dot(tipv.co - v.co) > 0: n_ = -n_
                            other = [e for e in le if e is not tp[0]][0]
                            base = proj(v.co + (xa + xb) * 0.5 + n_ * min(0.3 * w.length, 0.3 * other.calc_length()))
                i = vid[key] = len(verts); verts.append(base - D * depth_at(v)); recipe.append((2, D, base))
            return i

        def add(vs, r, part, m, cs, src):
            faces.append(tuple(vs)); f_reg.append(r); f_part.append(part); f_mat.append(m); f_cid.append(cs); f_src.append(src)

        ref_n = []; tip_done = set()
        for f in bm.faces:
            r = reg[f.index]
            if r not in use: continue
            m = mats[f.index] if mats is not None else 0
            cids = [corner[(f.index, l.vert.index)] for l in f.loops]
            add([vfan(c, 0) if copies[c]['fan'] else vint(c, z_top + dzr.get(r, 0.0), 't') for c in cids], r, PART_TOP, m, cids, ('f', f.index)); ref_n.append(tuple(f.normal))
            if closed:
                bt = [vfan(c, K) if copies[c]['fan'] else vint(c, z_bot, 'b') for c in cids]
                add(bt[:1] + bt[:0:-1], r, PART_BOTTOM, m, cids, ('f', f.index)); ref_n.append(None)
            for l in f.loops:
                kind = delim.get(l.edge.index)
                if kind is None or (kind == 'B' and not plates): continue
                a = corner[(f.index, l.vert.index)]; b = corner[(f.index, l.link_loop_next.vert.index)]
                for k in range(K):
                    add((vfan(a, k + 1), vfan(b, k + 1), vfan(b, k), vfan(a, k)), r, PART_RIM, m, (a, b), ('e', l.edge.index)); ref_n.append(None)
                if not plates:
                    va = l.vert; vb = l.link_loop_next.vert
                    if kite and (va.index in tips or vb.index in tips):   # line end of a U groove: one quad closes the floor for both sides
                        if l.edge.index in tip_done: continue
                        tip_done.add(l.edge.index)
                        g_ = [x for x in l.edge.link_faces if x is not f][0]
                        if va.index in tips: q = (vfan(a, K), vfan(corner[(g_.index, vb.index)], K), vfloor(vb), vfan(b, K))
                        else: q = (vfloor(va), vfan(corner[(g_.index, va.index)], K), vfan(b, K), vfan(a, K))
                        add(q, r, PART_FLOOR, m, (a, b, corner[(g_.index, va.index)], corner[(g_.index, vb.index)]), ('e', l.edge.index)); ref_n.append(None)
                    else:
                        add((vfloor(va), vfloor(vb), vfan(b, K), vfan(a, K)), r, PART_FLOOR, m, (a, b), ('e', l.edge.index)); ref_n.append(None)
        if thick > 0.0:
            # the inner side of the shell: the same faces turned round, laid flat on the surface moved in by the
            # thickness (the loops of a groove side by side, so no strip has zero width), joined at open borders
            n0 = len(verts); d_in = 0.15 * max(prof[0][0], 1e-5)
            for kind, a_, b_ in recipe:
                if kind == 0:                # one direction per source vertex for all its copies: the strips keep their width
                    c = copies[a_]; d_ = prof[b_][0] + (K + 1 - b_) * d_in        # every loop a little further in than the next
                    x = (c['M0'] * off(c['ea'], d_, 0.0) + c['M1'] * off(c['eb'], d_, 0.0)) * c['scale']
                    verts.append(proj(c['v'].co + x) - d_all(c['v']) * thick)
                elif kind == 1: verts.append(b_ - copies[a_]['D'] * thick)
                else: verts.append(b_ - a_ * thick)
            half = set()
            for f_ in faces:
                for i in range(len(f_)): half.add((f_[i], f_[(i + 1) % len(f_)]))
            for fi in range(len(faces)):
                f_ = faces[fi]
                add([f_[0] + n0] + [v_ + n0 for v_ in f_[:0:-1]], f_reg[fi], PART_BOTTOM, f_mat[fi], f_cid[fi], f_src[fi]); ref_n.append(None)
                for i in range(len(f_)):
                    a_, b_ = f_[i], f_[(i + 1) % len(f_)]
                    if (b_, a_) not in half:
                        add((b_, a_, a_ + n0, b_ + n0), f_reg[fi], PART_RIM, f_mat[fi], f_cid[fi], f_src[fi]); ref_n.append(None)
        return (np.array([tuple(p) for p in verts], np.float64).reshape(-1, 3), faces, f_reg, f_part, f_mat, ref_n, f_cid, f_src)

    # ---- build; where a face comes out degenerate, folded, flipped or cutting another one, the copies around it slide
    # only half as far, and the build runs again (the gap gets narrower there instead of the mesh going wrong)
    rounds = 0; shrunk = set(); s_floor = 0.05 if plates else 0.2
    while True:
        P, faces, f_reg, f_part, f_mat, ref_n, f_cid, f_src = emit()
        if not o.get('repair', True) or rounds >= 6: break
        q = check(P, faces, ref_n, isect=src_isect == 0)       # a surface that cuts itself cannot be repaired by sliding less
        todo = {c_ for fi in q['bad_faces'] for c_ in f_cid[fi] if copies[c_]['fan'] and copies[c_]['scale'] > s_floor}
        if not todo: break
        for c_ in todo: copies[c_]['scale'] *= 0.5
        shrunk |= todo; rounds += 1
    rep = dict(mode=o['mode'], regions=len(use), regions_total=nreg, line_edges=n_line, dangling_line_edges=dangling,
               profile_loops=K + 1, rings=rings_made, outline=dict(out_info, shape=outline, max_move=round(out_info['max_move'], 5)), ignored_line_edges=ignored, line_ends=len(tips), clamped=clamped, min_scale=round(min_scale, 3), repaired=len(shrunk), repair_rounds=rounds, concave_lines=len(conc), convex_lines=len(conv),
               src_faces=nf, src_self_isect=src_isect, src_nonquads=sum(1 for f in bm.faces if len(f.verts) != 4),
               src_boundary=sum(1 for k in delim.values() if k == 'B'), build_ms=round((time.perf_counter() - T0) * 1000, 1))
    return dict(verts=P, faces=faces, region=f_reg, part=f_part, mat=f_mat, ref_normals=ref_n, src=f_src, dangling=dang, report=rep)


def build_lines(bm, line, opts=None, face_ok=None, mats=None):
    """bm: the surface (local coordinates, consistent face normals, manifold). line: set of edge indices that are panel
    lines. face_ok: PLATES only - build just the regions that contain one of these face indices. mats: per-face material
    index. -> dict(verts (n, 3) float array, faces [tuples], region, part, mat (per face), bad (per face, 0 / 1),
    report {... 'check': the validity report of the result, 'valid': bool})
    opts['on_invalid']: 'SKIP' (default) - what still fails the check after the automatic repair is left out: in PLATES
    the plates concerned, in SKIN the line edges concerned (no groove there), so the result is valid; 'KEEP' - everything
    is kept and the faces concerned are flagged in 'bad'."""
    o = dict(DEFAULTS); o.update(opts or {})
    plates = o['mode'] == 'PLATES'; skip = o.get('on_invalid', 'SKIP') == 'SKIP'
    closed = (plates and bool(o.get('closed', True))) or (not plates and o.get('thickness', 0.0) > 0.0)
    line = set(line); dropped_edges = 0; dropped_regions = []; first = None; eased = 0; attempt = 0
    round0 = float(o.get('roundness', 1.0))
    while True:
        res = _build(bm, line, o, face_ok, mats)
        q = check(res['verts'], res['faces'], res['ref_normals'], isect=True, expect_closed=closed or None)
        if first is None: first = len(res['faces'])
        if q['valid'] or not skip: break
        # a round outline that folds a face (a ring that turns a corner inside one face cannot be made fully round):
        # ease the roundness before giving anything up
        if o.get('outline', 'CAGE') != 'CAGE' and eased < 5 and o.get('roundness', 1.0) > 0.05 and dropped_edges == 0:
            o['roundness'] = float(o.get('roundness', 1.0)) * 0.75; eased += 1; continue
        attempt += 1
        if attempt > 5: break
        drop = set()
        for fi in q['bad_faces']:
            kind, i = res['src'][fi]
            if kind == 'e': drop.add(i)
            else: drop.update(e.index for v in bm.faces[i].verts for e in v.link_edges if e.index in line)
        drop &= line
        if plates: drop &= res['dangling']        # plates: only slits inside a plate are given up; a border never is
        if not drop: break
        line -= drop; dropped_edges += len(drop)
        if not line: raise LinesError("no panel line can hold this groove: use a higher Level / Density, or a smaller Gap, Bevel and Depth")
    if plates and skip and not q['valid']:
        badr = {res['region'][fi] for fi in q['bad_faces']}
        keep = [i for i, r in enumerate(res['region']) if r not in badr]
        if not keep: raise LinesError("no region can hold this profile: use a higher Level / Density, or a smaller Gap, Bevel and Height")
        used = sorted({v for i in keep for v in res['faces'][i]}); remap = {v: k for k, v in enumerate(used)}
        res = dict(res, verts=res['verts'][used], faces=[tuple(remap[v] for v in res['faces'][i]) for i in keep],
                   **{k: [res[k][i] for i in keep] for k in ('region', 'part', 'mat', 'ref_normals', 'src')})
        res['report'] = dict(res['report'])
        dropped_regions = sorted(badr)
        q = check(res['verts'], res['faces'], res['ref_normals'], isect=True, expect_closed=closed or None)
    bad = np.zeros(len(res['faces']), np.int32); bad[[i for i in q['bad_faces'] if i < len(bad)]] = 1
    res['bad'] = bad.tolist()
    r = res['report']; r['dropped_line_edges'] = dropped_edges; r['dropped_regions'] = len(dropped_regions)
    if eased: r['outline']['eased_to'] = round(float(o.get('roundness', 1.0)) / max(round0, 1e-9), 3)
    r['regions'] -= len(dropped_regions)
    qq = dict(q); qq.pop('bad_faces', None); r['check'] = qq; r['valid'] = q['valid']
    return res


# ------------------------------------------------------------------------------------------------ validity
def check(P, faces, ref_normals=None, isect=True, expect_closed=None, sliver_deg=10.0, parts_may_overlap=False):
    """validity of a face list (P: (n, 3) array, faces: index tuples). -> report dict with 'valid' and 'problems'.
    Faces: different corners, an area, convex (every corner turns the same way as the face), quads not folded along
    either diagonal; topology: every edge has 1 or 2 faces with opposite directions; closed shells have a positive
    volume; no two faces without a common vertex intersect. expect_closed: True = any open edge is a problem,
    None = open edges are only counted. parts_may_overlap: intersections between two different shells are counted as
    'shell_overlaps' and are no problem (an assembly of parts that sit on or in each other); those inside one shell
    still are."""
    P = np.asarray(P, np.float64).reshape(-1, 3); nf = len(faces)
    cnt = np.fromiter((len(f) for f in faces), np.int32, nf) if nf else np.zeros(0, np.int32)
    out = dict(faces=nf, verts=int(len(P)), quads=int((cnt == 4).sum()), tris=int((cnt == 3).sum()), ngons=int((cnt > 4).sum()))
    out['pct_quad'] = round(100.0 * out['quads'] / max(nf, 1), 2)
    scale = float(np.ptp(P, axis=0).max()) if len(P) else 1.0; eps_a = (scale * 1e-6) ** 2
    m_deg = np.zeros(nf, bool); m_ncv = np.zeros(nf, bool); m_fold = np.zeros(nf, bool); m_flip = np.zeros(nf, bool)
    min_ang = 180.0; max_warp = 0.0; slivers = 0
    vol6 = np.zeros(nf); ha = []; hb = []; hf = []
    for n in sorted(set(cnt.tolist())):
        idx = np.flatnonzero(cnt == n); F = np.array([faces[i] for i in idx], np.int64).reshape(-1, n)
        p = P[F]; e = np.roll(p, -1, 1) - p; ep = np.roll(e, 1, 1)
        cr = np.cross(ep, e)                                   # corner i: (p[i+1] - p[i]) x (p[i-1] - p[i])
        nrm = cr.sum(1); L = np.linalg.norm(nrm, axis=1); el = np.linalg.norm(e, axis=2)
        rep_v = np.zeros(len(F), bool)
        for a in range(n):
            for b in range(a + 1, n): rep_v |= F[:, a] == F[:, b]
        deg = rep_v | (L < eps_a) | (el.min(1) < scale * 1e-7)
        nu = nrm / np.maximum(L, 1e-300)[:, None]; dots = (cr * nu[:, None, :]).sum(2)
        ncv = ~deg & (dots.min(1) <= 1e-9 * L)
        ca = np.clip(-(e * ep).sum(2) / np.maximum(el * np.roll(el, 1, 1), 1e-300), -1, 1); ma = np.degrees(np.arccos(ca)).min(1)
        if (~deg).any(): min_ang = min(min_ang, float(ma[~deg].min()))
        slivers += int((~deg & (ma < sliver_deg)).sum())
        fold = np.zeros(len(F), bool)
        if n == 4:
            for (i0_, i1_, i2_, i3_) in ((0, 1, 2, 3), (1, 2, 3, 0)):
                n1 = np.cross(p[:, i1_] - p[:, i0_], p[:, i2_] - p[:, i0_]); n2 = np.cross(p[:, i2_] - p[:, i0_], p[:, i3_] - p[:, i0_])
                la = np.linalg.norm(n1, axis=1) * np.linalg.norm(n2, axis=1); c_ = (n1 * n2).sum(1) / np.maximum(la, 1e-300)
                ok = la > 1e-30; fold |= ok & (c_ < 0) & ~deg
                g = ok & ~deg & (c_ >= 0)
                if g.any(): max_warp = max(max_warp, float(np.degrees(np.arccos(np.clip(c_[g], -1, 1))).max()))
        m_deg[idx] = deg; m_ncv[idx] = ncv; m_fold[idx] = fold
        if ref_normals is not None:
            has = np.array([ref_normals[i] is not None for i in idx], bool)
            if has.any():
                R = np.array([ref_normals[i] for i in idx[has]], np.float64)
                m_flip[idx[has]] = ~deg[has] & ((nu[has] * R).sum(1) <= 0.0)
        s6 = np.zeros(len(F))
        for i in range(1, n - 1): s6 += (p[:, 0] * np.cross(p[:, i], p[:, i + 1])).sum(1)
        vol6[idx] = s6
        for i in range(n): ha.append(F[:, i]); hb.append(F[:, (i + 1) % n]); hf.append(idx)
    out.update(degenerate=int(m_deg.sum()), nonconvex=int(m_ncv.sum()), folded=int(m_fold.sum()), flipped=int(m_flip.sum()),
               min_angle_deg=round(min_ang, 2), max_warp_deg=round(max_warp, 2), slivers=int(slivers))
    bad = set(np.flatnonzero(m_deg | m_ncv | m_fold | m_flip).tolist())
    # topology
    par = np.arange(nf)
    if nf:
        A = np.concatenate(ha); B = np.concatenate(hb); Fi = np.concatenate(hf); nv = int(max(A.max(), B.max())) + 1
        _, hc = np.unique(A * nv + B, return_counts=True); out['winding_errors'] = int((hc > 1).sum())
        key = np.minimum(A, B) * nv + np.maximum(A, B); order = np.argsort(key, kind='stable'); ks = key[order]; fs = Fi[order]
        start = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]); num = np.diff(np.r_[start, len(ks)])
        out['boundary_edges'] = int((num == 1).sum()); out['nonmanifold_edges'] = int((num > 2).sum())
        par = list(range(nf))

        def find(x):
            while par[x] != x: par[x] = par[par[x]]; x = par[x]
            return x
        same = np.flatnonzero(ks[1:] == ks[:-1])
        for a_, b_ in zip(fs[same].tolist(), fs[same + 1].tolist()):
            ra, rb = find(a_), find(b_)
            if ra != rb: par[ra] = rb
        root = np.fromiter((find(i) for i in range(nf)), np.int64, nf)
        open_r = set(root[fs[start[num == 1]]].tolist())
        roots, inv = np.unique(root, return_inverse=True); vols = np.zeros(len(roots)); np.add.at(vols, inv, vol6 / 6.0)
        closed_r = [r not in open_r for r in roots.tolist()]
        out['shells'] = len(roots); out['closed_shells'] = int(sum(closed_r))
        inv_r = {r for r, c_, v_ in zip(roots.tolist(), closed_r, vols.tolist()) if c_ and v_ <= 0.0}
        # an inside-out closed shell inside a bigger regular one is a cavity (a hollow solid, e.g. after Solidify)
        cav = set()
        if inv_r:
            vidx = {}
            for fi, f in enumerate(faces): vidx.setdefault(int(root[fi]), []).extend(f)
            bb = {r: (P[sorted(set(vidx[r]))].min(0), P[sorted(set(vidx[r]))].max(0)) for r, c_ in zip(roots.tolist(), closed_r) if c_}
            vd = dict(zip(roots.tolist(), vols.tolist()))
            for r in inv_r:
                lo, hi = bb[r]
                if any(r2 not in inv_r and vd[r2] > -vd[r] and (bb[r2][0] <= lo + 1e-9).all() and (bb[r2][1] >= hi - 1e-9).all() for r2 in bb): cav.add(r)
        inv_r -= cav; out['cavities'] = len(cav)
        out['inverted_shells'] = len(inv_r)
        if inv_r: bad |= set(np.flatnonzero(np.isin(root, list(inv_r))).tolist()[:500])
    else:
        out.update(winding_errors=0, boundary_edges=0, nonmanifold_edges=0, shells=0, closed_shells=0, inverted_shells=0, cavities=0)
    out['watertight'] = out['boundary_edges'] == 0 and out['nonmanifold_edges'] == 0
    if isect and nf:
        tree = BVHTree.FromPolygons([tuple(p_) for p_ in P.tolist()], [tuple(f) for f in faces], all_triangles=False, epsilon=0.0)
        n_ = 0; n_x = 0; fsets = [set(f) for f in faces]
        for a, b in tree.overlap(tree):
            if a >= b or fsets[a] & fsets[b]: continue
            if parts_may_overlap and root[a] != root[b]: n_x += 1; continue
            n_ += 1; bad.add(a); bad.add(b)
        out['self_isect'] = n_; out['shell_overlaps'] = n_x
    pr = []
    for k, label in (('degenerate', "degenerate faces"), ('nonconvex', "non-convex faces"), ('folded', "folded quads"),
                     ('flipped', "flipped faces"), ('nonmanifold_edges', "non-manifold edges"),
                     ('winding_errors', "edges with inconsistent winding"), ('inverted_shells', "inside-out shells"),
                     ('self_isect', "self-intersecting face pairs")):
        if out.get(k): pr.append(f"{out[k]} {label}")
    if expect_closed and out['boundary_edges']: pr.append(f"{out['boundary_edges']} open edges")
    out['problems'] = pr; out['valid'] = not pr; out['bad_faces'] = sorted(bad)[:4000]
    return out


# ------------------------------------------------------------------------------------------------ Blender side
SOURCES = ('qp', 'seam', 'sharp', 'crease', 'material', 'pick')
LINE_ATTR = "qp_line"
PICK_ATTR = "qp_line_pick"


def cage_lines(me, sources, angle_deg=0.0):
    """-> (edge index set, set of frozenset(cage face a, cage face b), picked cage faces or None) from an object-mode mesh"""
    bm = bmesh.new(); bm.from_mesh(me); bm.edges.ensure_lookup_table(); bm.normal_update()
    ql = bm.edges.layers.int.get(LINE_ATTR); cl = bm.edges.layers.float.get("crease_edge")
    pk = bm.faces.layers.int.get(PICK_ATTR)
    edges = set(); pairs = set(); ang = math.radians(angle_deg) if angle_deg > 0 else None
    for e in bm.edges:
        if len(e.link_faces) != 2: continue
        hit = ('qp' in sources and ql is not None and e[ql] != 0) or ('seam' in sources and e.seam) or \
              ('sharp' in sources and not e.smooth) or ('crease' in sources and cl is not None and e[cl] > 0.0) or \
              ('material' in sources and e.link_faces[0].material_index != e.link_faces[1].material_index) or \
              ('pick' in sources and pk is not None and (e.link_faces[0][pk] != 0) != (e.link_faces[1][pk] != 0))
        if not hit and ang is not None:
            try: hit = e.calc_face_angle() >= ang
            except ValueError: hit = False
        if hit:
            edges.add(e.index); pairs.add(frozenset((e.link_faces[0].index, e.link_faces[1].index)))
    picked = {f.index for f in bm.faces if f[pk] != 0} if pk is not None else None
    counts = (len(bm.verts), len(bm.edges), len(bm.faces))
    bm.free()
    return edges, pairs, picked, counts


def surface_from_target(target, level, sources, angle_deg=0.0, density=0, picked_only=False, realise=None):
    """the evaluated target as a bmesh (target-local coordinates) with its line edges. realise(target, level) -> mesh
    with the face attribute qp_cage_face (qp_layout.realise). -> (bm, line set, face_ok or None, mats, info)"""
    if target.mode == 'EDIT': target.update_from_editmode()
    cedges, pairs, picked, counts = cage_lines(target.data, sources, angle_deg)
    me, ms = realise(target, level)
    try:
        bm = bmesh.new(); bm.from_mesh(me)
    finally:
        import bpy
        bpy.data.meshes.remove(me)
    bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table(); bm.normal_update()
    cf = bm.faces.layers.int.get("qp_cage_face")
    same = (len(bm.verts), len(bm.edges), len(bm.faces)) == counts
    if same: line = set(cedges)                                     # not subdivided: the cage edges themselves
    else:
        line = set()
        if cf is not None:
            for e in bm.edges:
                if len(e.link_faces) != 2: continue
                a, b = e.link_faces[0][cf], e.link_faces[1][cf]
                if a != b and frozenset((a, b)) in pairs: line.add(e.index)
    tags = [((f.index if same else (f[cf] if cf is not None else -1)), f.material_index) for f in bm.faces]
    nonquad = sum(1 for f in bm.faces if len(f.verts) != 4); steps = max(0, int(density)); auto = False
    if nonquad and steps == 0: steps = 1; auto = True
    for _ in range(steps):
        nb, line, tags = simple_subdivide(bm, line, tags); bm.free(); bm = nb
    face_ok = None
    if picked_only and picked: face_ok = {i for i, t in enumerate(tags) if t[0] in picked}
    info = dict(cage_lines=len(cedges), surface_lines=len(line), level=level, subdivided=not same, realise_ms=round(ms, 1),
                density=steps, auto_quads=auto, src_nonquads=nonquad)
    return bm, line, face_ok, [t[1] for t in tags], info


def write_mesh(me, res, smooth_angle=35.0):
    """fill an (empty) mesh from a build_lines result"""
    me.clear_geometry()
    me.from_pydata([tuple(p) for p in res['verts']], [], res['faces'])
    n = len(me.polygons)
    for name, vals in (("qp_region", res['region']), ("qp_part", res['part']), ("qp_bad", res['bad'])):
        a = me.attributes.new(name, 'INT', 'FACE'); a.data.foreach_set('value', np.array(vals, np.int32))
    if n:
        me.polygons.foreach_set('material_index', np.array(res['mat'], np.int32))
        me.polygons.foreach_set('use_smooth', np.ones(n, bool))
    me.update()
    if n and smooth_angle < 180.0:
        try: me.set_sharp_from_angle(angle=math.radians(smooth_angle))
        except Exception: pass
    return me


def check_object(ob, depsgraph=None, expect_closed=None, isect=True):
    """validity of a mesh object as it is shown (modifiers applied when a depsgraph is given)"""
    import bpy
    src = ob.evaluated_get(depsgraph) if depsgraph is not None else ob
    me = bpy.data.meshes.new_from_object(src, depsgraph=depsgraph) if depsgraph is not None else ob.data
    try:
        nv = len(me.vertices); P = np.empty(nv * 3, np.float64); me.vertices.foreach_get('co', P)
        faces = [tuple(p.vertices) for p in me.polygons]
        return check(P.reshape(-1, 3), faces, None, isect=isect, expect_closed=expect_closed)
    finally:
        if depsgraph is not None: bpy.data.meshes.remove(me)
