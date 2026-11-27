# SPDX-License-Identifier: GPL-3.0-or-later
"""v0.10 UV helpers for Finalize: UV quality metrics, overlap repair (silhouette seams on rolled lips) and
visibility-aware automatic seams for big smooth bodies.

- metrics(): islands, overlapping faces (Blender's own Select Overlap), area distortion (|ln| of the UV / 3D area ratio,
  area weighted), angle distortion (corner angle difference), texel density spread between islands (coefficient of
  variation), packing efficiency (UV area inside the unit square) and timing.
- repair_overlaps(): islands that still overlap themselves after unwrapping (a lip rolled over its own rim) get a seam
  ring where the face normal turns against the island's mean normal (the silhouette of the roll), are opened into discs
  again and re-unwrapped alone, then everything is packed again.
- auto seams: cut paths are shortest paths weighted by visibility (edges facing down / inside creases cost less than
  edges in plain view), existing seams and plate borders are kept; after unwrapping, islands that are still stretched
  get a cut from their worst stretched point to their border (at most 3 rounds)."""
import math, time, heapq
import bpy, bmesh
import numpy as np
from mathutils import Vector

UP = Vector((0.0, 0.0, 1.0))


# ------------------------------------------------------------------------------------------------ visibility weights
def edge_cost(e, up=UP):
    """cheap where nobody looks: undersides, concave creases, sharp edges"""
    n = (e.verts[0].normal + e.verts[1].normal)
    n = n.normalized() if n.length > 1e-9 else up
    vis = 0.5 + 0.5 * n.dot(up)                         # 1 = faces up (in view), 0 = faces down
    lf = e.link_faces; crease = 0.0; concave = False
    if len(lf) == 2:
        crease = max(0.0, 1.0 - lf[0].normal.dot(lf[1].normal))
        c0 = lf[0].calc_center_median(); concave = (lf[1].calc_center_median() - c0).dot(lf[0].normal) > 0
    w = 0.15 + vis * (1.0 - min(0.8, crease * 2.0)) * (0.5 if concave else 1.0)
    return e.calc_length() * w


def dijkstra(bm, srcs, verts, stop, cost):
    """shortest vertex path from srcs to any vertex in stop (restricted to verts); returns (hit, prev)"""
    dist = {v: 0.0 for v in srcs}; prev = {v: None for v in srcs}
    pq = [(0.0, v) for v in srcs]; heapq.heapify(pq); done = set()
    while pq:
        d, x = heapq.heappop(pq)
        if x in done: continue
        done.add(x)
        if stop is not None and x in stop and prev[x] is not None: return x, prev
        for e in bm.verts[x].link_edges:
            y = e.other_vert(bm.verts[x]).index
            if y not in verts or y in done: continue
            nd = d + cost[e.index]
            if nd < dist.get(y, 1e30): dist[y] = nd; prev[y] = (x, e); heapq.heappush(pq, (nd, y))
    if stop is None and done:
        far = max(done, key=lambda v: dist[v]); return far, prev
    return None, prev


# ------------------------------------------------------------------------------------------------ metrics
def _poly_arrays(me):
    n = len(me.polygons)
    st = np.zeros(n, dtype=np.int64); tot = np.zeros(n, dtype=np.int64)
    me.polygons.foreach_get("loop_start", st); me.polygons.foreach_get("loop_total", tot)
    lv = np.zeros(len(me.loops), dtype=np.int64); me.loops.foreach_get("vertex_index", lv)
    co = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    uv = np.zeros(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    return st, tot, lv, co, uv


def _areas_angles(st, tot, lv, co, uv):
    """per polygon 3D area, UV area (signed sum of a fan) and per-corner angle differences (deg)"""
    a3 = np.zeros(len(st)); a2 = np.zeros(len(st)); angd = []
    for k in np.unique(tot):
        idx = np.where(tot == k)[0]
        L = st[idx][:, None] + np.arange(k)[None, :]
        P = co[lv[L]]; Q = uv[L]
        # areas: fan from corner 0
        c3 = np.zeros((len(idx), 3)); c2 = np.zeros(len(idx))
        for j in range(1, k - 1):
            c3 += np.cross(P[:, j] - P[:, 0], P[:, j + 1] - P[:, 0])
            d1 = Q[:, j] - Q[:, 0]; d2 = Q[:, j + 1] - Q[:, 0]; c2 += d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        a3[idx] = 0.5 * np.linalg.norm(c3, axis=1); a2[idx] = 0.5 * np.abs(c2)
        def ang(X):
            a = np.roll(X, 1, axis=1) - X; b = np.roll(X, -1, axis=1) - X
            na = np.linalg.norm(a, axis=2); nb = np.linalg.norm(b, axis=2)
            c = np.sum(a * b, axis=2) / np.maximum(na * nb, 1e-20)
            return np.degrees(np.arccos(np.clip(c, -1, 1)))
        angd.append(np.abs(ang(P) - ang(Q)).ravel())
    return a3, a2, (np.concatenate(angd) if angd else np.zeros(0))


def overlapping_faces(context, ob):
    """faces Blender's Select Overlap marks (all corners selected); None if the operator is unavailable"""
    me = ob.data; vl = context.view_layer
    for o in vl.objects:
        if o.select_get(): o.select_set(False)
    ob.select_set(True); vl.objects.active = ob
    if context.mode != 'OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
    # stale UV selection left on hidden faces would be counted as overlapping: clear it, and check every face
    for nm in [a.name for a in me.attributes if a.name.startswith((".uv_select", ".vs.", ".es.", ".pn."))]:
        a = me.attributes.get(nm)
        if a is not None and a.data_type == 'BOOLEAN' and not nm.startswith(".pn."):
            a.data.foreach_set("value", np.zeros(len(a.data), dtype=bool))
    hid = np.zeros(len(me.polygons), dtype=bool); me.polygons.foreach_get("hide", hid)
    if hid.any(): me.polygons.foreach_set("hide", np.zeros(len(me.polygons), dtype=bool))
    try:
        bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='DESELECT')
        bpy.ops.uv.select_overlap(extend=False)
    except Exception:
        if context.mode != 'OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
        return None
    bpy.ops.object.mode_set(mode='OBJECT')
    a = me.attributes.get(".uv_select_vert") or me.attributes.get(".vs." + me.uv_layers.active.name)
    if a is None: return None
    sel = np.zeros(len(me.loops), dtype=bool); a.data.foreach_get("value", sel)
    out = [p.index for p in me.polygons if all(sel[li] for li in p.loop_indices)]
    if hid.any(): me.polygons.foreach_set("hide", hid)
    return out


def seam_islands(bm):
    seen = set(); out = []
    for f0 in bm.faces:
        if f0.index in seen: continue
        st = [f0]; seen.add(f0.index); fs = [f0]
        while st:
            f = st.pop()
            for e in f.edges:
                if e.seam or len(e.link_faces) != 2: continue
                g = e.link_faces[0] if e.link_faces[1] is f else e.link_faces[1]
                if g.index not in seen: seen.add(g.index); st.append(g); fs.append(g)
        out.append(fs)
    return out


def metrics(context, ob, tex_size=2048, overlaps=True):
    t0 = time.perf_counter(); me = ob.data
    st, tot, lv, co, uv = _poly_arrays(me)
    a3, a2, angd = _areas_angles(st, tot, lv, co, uv)
    A3 = a3.sum() or 1.0; A2 = a2.sum() or 1.0
    ok = (a3 > 1e-14) & (a2 > 1e-16)
    r = np.ones_like(a3); r[ok] = (a2[ok] / A2) / (a3[ok] / A3)
    lr = np.abs(np.log(r[ok])); w = a3[ok]
    bm = bmesh.new(); bm.from_mesh(me); isl = [np.array([f.index for f in fs]) for fs in seam_islands(bm)]; bm.free()
    dens = []; dw = []
    for ii in isl:
        s3 = a3[ii].sum(); s2 = a2[ii].sum()
        if s3 > 1e-12: dens.append(math.sqrt(s2 / s3) * tex_size); dw.append(s3)
    dens = np.array(dens); dw = np.array(dw)
    mu = float(np.average(dens, weights=dw)) if len(dens) else 0.0
    cv = float(math.sqrt(np.average((dens - mu) ** 2, weights=dw)) / mu) if mu > 0 else 0.0
    inside = (uv >= -1e-6).all(1) & (uv <= 1 + 1e-6).all(1)
    out = dict(faces=len(me.polygons), islands=len(isl),
               area_distortion_mean=round(float(np.average(lr, weights=w)), 4) if len(lr) else 0.0,
               area_distortion_p95=round(float(np.percentile(lr, 95)), 4) if len(lr) else 0.0,
               angle_distortion_mean_deg=round(float(angd.mean()), 2) if len(angd) else 0.0,
               angle_distortion_p95_deg=round(float(np.percentile(angd, 95)), 2) if len(angd) else 0.0,
               texel_density_px_per_m=round(mu, 1), texel_density_cv=round(cv, 4),
               packing_efficiency=round(float(A2), 4), uv_in_unit_square=bool(inside.all()))
    if overlaps:
        ov = overlapping_faces(context, ob); out["overlapping_faces"] = None if ov is None else len(ov)
        if ov:
            # split Blender's count: faces really covering another face vs. faces whose own triangles fold (a twisted /
            # concave quad on a rolled lip: Select Overlap flags it although no other face lies there)
            st, tot = st, tot
            between = [i for i in ov if _covers_other(i, st, tot, uv)]
            out["overlap_between_faces"] = len(between); out["overlap_self_folded_faces"] = len(ov) - len(between)
        elif ov is not None:
            out["overlap_between_faces"] = 0; out["overlap_self_folded_faces"] = 0
    out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return out


def _seg_x(a, b, c, d):
    def cr(o, p, q): return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    d1, d2, d3, d4 = cr(c, d, a), cr(c, d, b), cr(a, b, c), cr(a, b, d)
    return (d1 * d2 < -1e-18) and (d3 * d4 < -1e-18)


def _inside(p, P):
    x, y = p; ins = False; n = len(P)
    for i in range(n):
        x1, y1 = P[i]; x2, y2 = P[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-30) + x1: ins = not ins
    return ins


def _covers_other(i, st, tot, uv, _cache={}):
    """does UV face i properly overlap any other face (edge crossing or a corner inside)?"""
    key = (id(uv), len(uv), float(uv.sum()))
    if _cache.get("key") != key:
        lo = np.array([uv[s_:s_ + t_].min(0) for s_, t_ in zip(st, tot)]); hi = np.array([uv[s_:s_ + t_].max(0) for s_, t_ in zip(st, tot)])
        _cache.clear(); _cache.update(key=key, lo=lo, hi=hi)
    lo, hi = _cache["lo"], _cache["hi"]
    m = (lo[:, 0] < hi[i, 0]) & (hi[:, 0] > lo[i, 0]) & (lo[:, 1] < hi[i, 1]) & (hi[:, 1] > lo[i, 1]); m[i] = False
    P = uv[st[i]:st[i] + tot[i]]
    for j in np.where(m)[0]:
        Q = uv[st[j]:st[j] + tot[j]]
        shared = {tuple(np.round(p, 7)) for p in P} & {tuple(np.round(q, 7)) for q in Q}
        for a in range(len(P)):
            for b in range(len(Q)):
                if _seg_x(P[a], P[(a + 1) % len(P)], Q[b], Q[(b + 1) % len(Q)]): return True
        cP = P.mean(0); cQ = Q.mean(0)
        if _inside(cP, Q) or _inside(cQ, P):
            if len(shared) < 2: return True
    return False


# ------------------------------------------------------------------------------------------------ seams
def silhouette_seams(bm, faces, t=0.0):
    """seam ring where the faces of an island turn against its mean normal (the rim of a rolled lip); t > 0 also
    separates walls standing steeply on the island's main direction (cos of the angle to the mean normal < t)"""
    fs = set(faces); m = Vector()
    for f in faces: m += f.normal * f.calc_area()
    if m.length < 1e-12: return 0
    m.normalize(); n = 0
    for f in faces:
        for e in f.edges:
            if e.seam: continue
            lf = e.link_faces
            if len(lf) != 2 or lf[0] not in fs or lf[1] not in fs: continue
            d0 = lf[0].normal.dot(m); d1 = lf[1].normal.dot(m)
            if (d0 > t) != (d1 > t): e.seam = True; n += 1
    return n


def plane_split(bm, faces):
    """fallback for an overlapping island without a silhouette: cut it across its longest axis at the centre"""
    P = np.array([f.calc_center_median() for f in faces]); c = P.mean(0)
    ax = int(np.argmax(P.max(0) - P.min(0))); fs = set(faces); n = 0
    side = {f: f.calc_center_median()[ax] >= c[ax] for f in faces}
    for f in faces:
        for e in f.edges:
            lf = e.link_faces
            if len(lf) == 2 and lf[0] in fs and lf[1] in fs and side[lf[0]] != side[lf[1]] and not e.seam: e.seam = True; n += 1
    return n


def stretch_cuts(bm, a2, a3, thr=0.5, min_faces=150, max_cuts=8):
    """one cut per stretched island: from the vertex of its worst stretched face to the island border (visibility
    weighted). a2 / a3: per face UV / 3D areas of the current unwrap. Returns edges added."""
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    A2 = a2.sum() or 1.0; A3 = a3.sum() or 1.0
    cost = {e.index: edge_cost(e) for e in bm.edges}; added = 0; cuts = 0
    for fs in sorted(seam_islands(bm), key=len, reverse=True):
        if len(fs) < min_faces or cuts >= max_cuts: continue
        ii = np.array([f.index for f in fs]); ok = (a3[ii] > 1e-14) & (a2[ii] > 1e-16)
        if not ok.any(): continue
        # stretch relative to the island's own scale (average_islands_scale equalises islands)
        r = np.zeros(len(ii)); s2 = a2[ii].sum(); s3 = a3[ii].sum()
        r[ok] = np.abs(np.log((a2[ii][ok] / s2) / (a3[ii][ok] / s3)))
        if np.percentile(r[ok], 95) < thr: continue
        worst = fs[int(np.argmax(r))]
        verts = {v.index for f in fs for v in f.verts}
        border = {v.index for f in fs for e in f.edges if e.seam or len(e.link_faces) != 2 for v in e.verts}
        src = worst.verts[0].index
        if not border or src in border: continue
        hit, prev = dijkstra(bm, [src], verts, border, cost)
        if hit is None: continue
        x = hit
        while prev[x] is not None:
            x, e = prev[x]
            if not e.seam: e.seam = True; added += 1
        cuts += 1
    return added


# ------------------------------------------------------------------------------------------------ unwrap passes
def _unwrap_selected(context, ob, faces, opts, pack=True):
    me = ob.data
    sel = np.zeros(len(me.polygons), dtype=bool)
    if faces is None: sel[:] = True
    else: sel[list(faces)] = True
    me.polygons.foreach_set("select", sel)
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        bpy.ops.mesh.select_mode(type='FACE')
        bpy.ops.uv.unwrap(method='CONFORMAL' if opts.get("uv_method") == 'CONFORMAL' else 'ANGLE_BASED', margin=0.0)
        if pack:
            bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT')
            try: bpy.ops.uv.average_islands_scale()
            except Exception: pass
            bpy.ops.uv.pack_islands(margin=opts.get("uv_margin", 0.005), rotate=True)
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')


def repair_overlaps(context, ob, opts, rep, rounds=4):
    """islands that overlap themselves get, round by round: a silhouette seam ring (normal turns against the island's
    mean normal), then a seam where steep walls start (cos < 0.45), then a plane cut, and finally the faces that still
    overlap become islands of their own; each time the islands are re-unwrapped and everything is repacked"""
    out = []; me = ob.data
    for rnd in range(rounds):
        ov = overlapping_faces(context, ob)
        if ov:                                  # only faces that really cover another face (self-folded quads can't be cut apart)
            st, tot, lv, co, uv = _poly_arrays(me); n_all = len(ov)
            ov = [i for i in ov if _covers_other(i, st, tot, uv)]
            if not ov:
                folded = overlapping_faces(context, ob) or []
                out.append(dict(round=rnd + 1, overlapping=0, self_folded=n_all, unfolded=unfold_faces(context, ob, folded, opts)))
                break
        if not ov: out.append(dict(round=rnd + 1, overlapping=0 if ov is not None else None)); break
        bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
        isl = seam_islands(bm); owner = {}
        for k, fs in enumerate(isl):
            for f in fs: owner[f.index] = k
        bad = sorted({owner[i] for i in ov}); added = 0; faces = []
        last = rnd == rounds - 1
        for k in bad:
            if last:
                # last resort: the faces that still overlap (twisted / sliver quads of a rolled lip) become their own
                # small islands - every face unwraps flat on its own, so nothing overlaps any more
                n = 0
                for i in ov:
                    if owner[i] != k: continue
                    for e in bm.faces[i].edges:
                        if not e.seam: e.seam = True; n += 1
            else:
                n = silhouette_seams(bm, isl[k], (0.0, 0.45)[min(rnd, 1)]) if rnd < 2 else 0
                if n == 0: n = plane_split(bm, isl[k])
            added += n; faces += [f.index for f in isl[k]]
        from . import qp_export as X
        added += X.cut_islands(bm)
        bm.to_mesh(me); bm.free()
        out.append(dict(round=rnd + 1, overlapping=len(ov), islands=len(bad), seams_added=added))
        _activate(context, ob)
        _unwrap_selected(context, ob, faces, opts)
    rep["overlap_repair"] = out


def unfold_faces(context, ob, idx, opts):
    """quads whose own two triangles fold over each other in UV (twisted sliver quads on a rolled lip): each becomes
    its own island with a rectangle UV sized from its 3D edge lengths; neighbours keep their UVs; then everything is
    rescaled and repacked. Returns how many faces were still flagged afterwards."""
    if not idx: return dict(faces=0, still_flagged=0)
    me = ob.data; uvl = me.uv_layers.active.data
    bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table(); n = 0
    for i in idx:
        for e in bm.faces[i].edges:
            if not e.seam: e.seam = True; n += 1
    bm.to_mesh(me); bm.free(); uvl = me.uv_layers.active.data
    for i in idx:
        p = me.polygons[i]; L = list(p.loop_indices); V = [me.vertices[me.loops[l].vertex_index].co for l in L]
        if len(L) == 4:
            w = 0.5 * ((V[1] - V[0]).length + (V[2] - V[3]).length); h = 0.5 * ((V[3] - V[0]).length + (V[2] - V[1]).length)
            R = [(0, 0), (w, 0), (w, h), (0, h)]
        else:
            import math
            r = math.sqrt(max(p.area, 1e-12) / len(L)); R = [(r * math.cos(2 * math.pi * k / len(L)), r * math.sin(2 * math.pi * k / len(L))) for k in range(len(L))]
        for l, q in zip(L, R): uvl[l].uv = q
    _activate(context, ob)
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT')
        try: bpy.ops.uv.average_islands_scale()
        except Exception: pass
        bpy.ops.uv.pack_islands(margin=opts.get("uv_margin", 0.005), rotate=True)
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
    still = overlapping_faces(context, ob)
    return dict(faces=len(idx), seams_added=n, still_flagged=None if still is None else len(still))


def auto_stretch(context, ob, opts, rep, rounds=3, thr=0.5):
    out = []; me = ob.data
    for rnd in range(rounds):
        st, tot, lv, co, uv = _poly_arrays(me)
        a3, a2, _ = _areas_angles(st, tot, lv, co, uv)
        bm = bmesh.new(); bm.from_mesh(me)
        n = stretch_cuts(bm, a2, a3, thr=thr)
        if n: bm.to_mesh(me)
        bm.free(); out.append(dict(round=rnd + 1, seams_added=n))
        if not n: break
        _activate(context, ob); _unwrap_selected(context, ob, None, opts)
    rep["auto_stretch"] = out


def _activate(context, ob):
    vl = context.view_layer
    if context.mode != 'OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
    for o in vl.objects:
        if o is not None and o.select_get(): o.select_set(False)
    ob.select_set(True); vl.objects.active = ob
