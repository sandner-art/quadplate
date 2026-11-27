# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Dan Sandner (https://github.com/sandner-art/quadplate)
"""v0.12 Round Cage Loop: shape the control cage itself so that the subdivided surface gets a truly round (or oval,
superelliptic, flat) outline - as a shape key, so the original blocking stays and a slider blends between the two.

Region      - a connected set of cage faces (the selection); its outline is the loop that is shaped.
Target      - a circle, ellipse or superellipse in the best plane of the loop (or the loop's own heights kept),
              centred on the loop's extent. With Even Spacing the cage vertices are spread at equal steps round it.
Limit fit   - a cage vertex is a control point: the subdivided surface does not pass through it. The control points are
              moved until the LIMIT positions of the loop vertices lie on the target (fixed-point iteration on the
              evaluated surface), then the size is balanced so that the surface between two vertices is as far outside
              the target as it is inside at the vertices.
Shape key   - everything is written to the key "QP Round" (Basis untouched), value 1.
Report      - how far the subdivided outline is from the target before and after, in percent of its radius."""
import json, math
import numpy as np
import bpy, bmesh
from mathutils import Vector

from . import qp_layout as lay
from . import qp_lines as ql

KEY_NAME = "QP Round"
SHAPE_ITEMS = [('CIRCLE', "Circle", "a circle with the mean radius of the loop"),
               ('ELLIPSE', "Ellipse", "an ellipse as wide and as high as the loop"),
               ('SUPERELLIPSE', "Superellipse", "rounded rectangle as wide and as high as the loop (Exponent: 2 = ellipse, higher = boxier)"),
               ('KEEP', "Keep Outline", "do not reshape the outline (use with Planar / Flat Cap to flatten only)")]


class CageError(ValueError):
    pass


def _loops_of(bm, faces):
    """outline loops of a face set: ordered vertex lists (each closed), longest first"""
    fs = set(faces); edges = [e for f in faces for e in f.edges if sum(1 for g in e.link_faces if g in fs) == 1]
    edges = list(dict.fromkeys(edges)); nxt = {}
    for e in edges:
        f = next(g for g in e.link_faces if g in fs); l = next(l_ for l_ in f.loops if l_.edge is e)
        nxt.setdefault(l.vert, []).append(l.link_loop_next.vert)                # along the face winding: region on the left
    loops = []; used = set()
    for v0 in list(nxt):
        if v0 in used: continue
        loop = [v0]; used.add(v0); v = v0
        while True:
            cand = [w for w in nxt.get(v, []) if w not in used or w is v0]
            if not cand: break
            w = cand[0]
            if w is v0: break
            loop.append(w); used.add(w); v = w
        if len(loop) >= 3: loops.append(loop)
    loops.sort(key=len, reverse=True)
    return loops


def _components(faces):
    fs = set(faces); seen = set(); out = []
    for f0 in faces:
        if f0 in seen: continue
        comp = [f0]; seen.add(f0); st = [f0]
        while st:
            f = st.pop()
            for e in f.edges:
                for g in e.link_faces:
                    if g in fs and g not in seen: seen.add(g); comp.append(g); st.append(g)
        out.append(comp)
    return out


def _curve(shape, a, b, th, expo):
    c, s = np.cos(th), np.sin(th)
    if shape == 'SUPERELLIPSE':
        p = 2.0 / max(1.2, expo)
        return a * np.sign(c) * np.abs(c) ** p, b * np.sign(s) * np.abs(s) ** p
    return a * c, b * s


def _ratio(shape, a, b, x, y, expo):
    """radius of a point divided by the target's radius in the same direction (1 = on the target)"""
    if shape == 'SUPERELLIPSE':
        n = max(1.2, expo); return (np.abs(x / a) ** n + np.abs(y / b) ** n) ** (1.0 / n)
    return np.hypot(x / a, y / b)


def ensure_key(ob):
    me = ob.data
    if me.shape_keys is None: ob.shape_key_add(name="Basis", from_mix=False)
    kb = me.shape_keys.key_blocks.get(KEY_NAME)
    if kb is None:
        kb = ob.shape_key_add(name=KEY_NAME, from_mix=False); kb.value = 1.0
    return kb


def _outline_eval(cage, level, region):
    """positions of the evaluated vertices on the outline of a cage face set"""
    me, _ = lay.realise(cage, level)
    try:
        bm = bmesh.new(); bm.from_mesh(me)
    finally:
        bpy.data.meshes.remove(me)
    cf = bm.faces.layers.int.get("qp_cage_face"); vs = set()
    for e in bm.edges:
        if len(e.link_faces) != 2: continue
        a, b = e.link_faces[0][cf] in region, e.link_faces[1][cf] in region
        if a != b: vs.update(v.index for v in e.verts)
    bm.verts.ensure_lookup_table()
    P = np.array([tuple(bm.verts[i].co) for i in sorted(vs)], np.float64).reshape(-1, 3); bm.free()
    return P


def _limit(cage, idx):
    """limit-surface positions of cage vertices (a subdivided vertex keeps the index of its cage vertex)"""
    me, _ = lay.realise(cage, 1)
    try:
        return np.array([tuple(me.vertices[i].co) for i in idx], np.float64).reshape(-1, 3)
    finally:
        bpy.data.meshes.remove(me)


def round_region(cage, face_ids, shape='CIRCLE', exponent=4.0, even=True, planar=True, flat_cap=False, fit=True,
                 neighbours=True, measure_level=3):
    """shape the outline of one connected cage face set in the shape key KEY_NAME. Object Mode. -> report dict"""
    me = cage.data
    bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table(); bm.verts.ensure_lookup_table()
    faces = [bm.faces[i] for i in face_ids]
    loops = _loops_of(bm, faces)
    if not loops: bm.free(); raise CageError("Round Cage Loop: the selection has no outline (the whole closed mesh is selected)")
    loop = [v.index for v in loops[0]]; n = len(loop)
    if n < 4: bm.free(); raise CageError(f"Round Cage Loop: the outline has only {n} cage vertices; at least 4 are needed")
    inner = sorted({v.index for f in faces for v in f.verts} - set(loop))
    ring = sorted({e.other_vert(v).index for v in loops[0] for e in v.link_edges} - set(loop) - set(inner))      # one edge outside the outline
    fn = sum((f.normal * f.calc_area() for f in faces), Vector((0, 0, 0)))
    region = set(face_ids); extra_loops = len(loops) - 1
    bm.free()
    kb = ensure_key(cage)
    K = np.empty(len(me.vertices) * 3, np.float64); kb.data.foreach_get('co', K); K = K.reshape(-1, 3)
    has_sub = any(m.type == 'SUBSURF' for m in cage.modifiers)
    # ---- the target from where the outline is now (on the surface if subdivided, else the cage vertices themselves)
    cur = _limit(cage, loop) if (fit and has_sub) else K[loop].copy()
    c = cur.mean(0); _, _, Vt = np.linalg.svd(cur - c); u, w, nrm = Vt[0], Vt[1], Vt[2]
    if np.dot(nrm, np.array(fn)) < 0: nrm = -nrm
    if np.dot(np.cross(u, w), nrm) < 0: w = -w
    x = (cur - c) @ u; y = (cur - c) @ w
    cx, cy = 0.5 * (x.min() + x.max()), 0.5 * (y.min() + y.max()); c = c + u * cx + w * cy; x -= cx; y -= cy
    h = (cur - c) @ nrm
    if shape == 'CIRCLE': a = b = float(np.hypot(x, y).mean())
    else: a = float(np.abs(x).max()); b = float(np.abs(y).max())
    if a < 1e-9 or b < 1e-9: raise CageError("Round Cage Loop: the outline has no extent")
    if shape == 'KEEP':
        tx, ty = x.copy(), y.copy()
    else:
        th = np.unwrap(np.arctan2(y / b, x / a)); sign = 1.0 if th[-1] >= th[0] else -1.0
        if even:
            step = sign * 2 * math.pi / n; k = np.arange(n)
            th = float(np.mean(th - step * k)) + step * k
        tx, ty = _curve(shape, a, b, th, exponent)
    before = None
    if has_sub:
        Pb = _outline_eval(cage, measure_level, region); xb = (Pb - c) @ u; yb = (Pb - c) @ w
        rb = _ratio('ELLIPSE' if shape == 'KEEP' else shape, a, b, xb, yb, exponent)
        before = dict(off_pct=round(float(np.abs(rb - 1).max()) * 100, 3), out_of_plane=round(float(np.ptp((Pb - c) @ nrm)), 5))

    def targets(scale):
        return c + np.outer(tx * scale, u) + np.outer(ty * scale, w) + (0.0 if planar else 1.0) * np.outer(h, nrm)

    def write(Kn):
        kb.data.foreach_set('co', Kn.reshape(-1)); me.update()

    def fit_to(T, Ti):
        """move the control points until the limit positions are on the targets"""
        nonlocal K
        idx = loop + inner_fit; goal = np.vstack([T, Ti]) if len(inner_fit) else T
        if not (fit and has_sub):
            K[idx] = goal; write(K); return 0.0
        err = 0.0
        for _ in range(14):
            L = _limit(cage, idx); d = goal - L; err = float(np.linalg.norm(d, axis=1).max())
            if err < 1e-6 * max(a, b): break
            K[idx] += d; write(K)
        return err
    inner_fit = inner if (flat_cap and inner) else []
    Ti = np.zeros((0, 3))
    if inner_fit:
        cur_i = _limit(cage, inner_fit) if (fit and has_sub) else K[inner_fit].copy()
        hm = float(np.mean((cur_i - c) @ nrm)) if not planar else 0.0
        Ti = cur_i - np.outer((cur_i - c) @ nrm - hm, nrm)                       # flat cap: the inside goes into the outline's plane
    err = fit_to(targets(1.0), Ti)
    after = None; passes = 1
    if has_sub:
        if fit and shape != 'KEEP':
            # the outline between two cage vertices also depends on the vertices beside it. The subdivided surface is
            # linear in the cage, so: measure how every free cage vertex moves every outline vertex (one small push
            # each), then solve for the moves that bring the whole outline onto the target (least squares; vertices
            # off the outline are held back more, so the hull changes as little as it has to)
            free = loop + inner + (ring if neighbours else []); m = len(free)
            E0 = _outline_eval(cage, measure_level, region); dlt = 0.05 * max(a, b)
            Wm = np.zeros((len(E0), m))
            for col, vi in enumerate(free):
                K[vi, 0] += dlt; write(K); Wm[:, col] = (_outline_eval(cage, measure_level, region)[:, 0] - E0[:, 0]) / dlt; K[vi, 0] -= dlt
            write(K)
            wn = float(np.linalg.norm(Wm)) / math.sqrt(max(m, 1))
            reg = np.array([0.03] * len(loop) + [0.12] * len(inner) + ([0.3] * len(ring) if neighbours else [])) * wn
            A = Wm.T @ Wm + np.diag(reg ** 2)
            for _ in range(5):
                E = _outline_eval(cage, measure_level, region); xe = (E - c) @ u; ye = (E - c) @ w; he = (E - c) @ nrm
                the = np.arctan2(ye / b, xe / a); qx, qy = _curve(shape, a, b, the, exponent)
                if shape == 'SUPERELLIPSE':             # the point of the target in the same direction, not at the same parameter
                    rr = _ratio(shape, a, b, xe, ye, exponent); qx, qy = xe / np.maximum(rr, 1e-9), ye / np.maximum(rr, 1e-9)
                T = c + np.outer(qx, u) + np.outer(qy, w) + np.outer(0.0 * he if planar else he, nrm)
                R = T - E
                if float(np.abs(R).max()) < 1e-5 * max(a, b): break
                K[free] += np.linalg.solve(A, Wm.T @ R); write(K); passes += 1
        Pa = _outline_eval(cage, measure_level, region); xa = (Pa - c) @ u; ya = (Pa - c) @ w
        ra = _ratio('ELLIPSE' if shape == 'KEEP' else shape, a, b, xa, ya, exponent)
        after = dict(off_pct=round(float(np.abs(ra - 1).max()) * 100, 3), out_of_plane=round(float(np.ptp((Pa - c) @ nrm)), 5), verts=int(len(Pa)))
    else:
        write(K)
    B = np.empty(len(me.vertices) * 3, np.float64); me.shape_keys.key_blocks[0].data.foreach_get('co', B); B = B.reshape(-1, 3)
    moved = float(np.linalg.norm(K - B, axis=1).max()); n_moved = int((np.linalg.norm(K - B, axis=1) > 1e-7).sum())
    return dict(shape=shape, cage_vertices=n, inner_vertices=len(inner_fit), radius=[round(a, 5), round(b, 5)], even=bool(even), planar=bool(planar),
                flat_cap=bool(inner_fit), limit_fit=bool(fit and has_sub), fit_error=round(err, 7), passes=passes, before=before, after=after,
                max_move=round(moved, 5), moved_vertices=n_moved, neighbours=bool(neighbours and has_sub and fit), other_loops_ignored=extra_loops, faces=sorted(region), loop=loop)


def surface_folds(cage, level=2):
    """number of self-intersecting face pairs of the subdivided cage"""
    me, _ = lay.realise(cage, level)
    try:
        n = len(me.vertices); P = np.empty(n * 3, np.float64); me.vertices.foreach_get('co', P)
        return ql.check(P.reshape(-1, 3), [tuple(p.vertices) for p in me.polygons], None, isect=True)['self_isect']
    finally:
        bpy.data.meshes.remove(me)


def round_selection(cage, face_ids, **kw):
    """every connected group of the given cage faces gets its outline shaped; -> list of reports (also in
    cage['qp_round_report']). A group whose shaping would make the subdivided surface cut itself is tried again without
    Planar (the outline keeps its heights); if it still folds, that group is put back as it was and reported."""
    me = cage.data
    bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
    comps = [[f.index for f in comp] for comp in _components([bm.faces[i] for i in face_ids])]; bm.free()
    if not comps: raise CageError("Round Cage Loop: select the faces whose outline should be shaped")
    kb = ensure_key(cage); kb.value = 1.0
    has_sub = any(m.type == 'SUBSURF' for m in cage.modifiers)
    base = surface_folds(cage) if has_sub else 0
    reps = []
    for comp in comps:
        K0 = np.empty(len(me.vertices) * 3, np.float64); kb.data.foreach_get('co', K0)
        tries = [(dict(kw), "")]
        if kw.get('planar', True): tries.append((dict(kw, planar=False), "Planar would fold the surface here: the outline keeps its heights (round seen along its axis)"))
        if kw.get('even', True): tries.append((dict(kw, planar=False, even=False), "the full shape would fold the surface here: the outline keeps its heights and the cage vertices their places round it"))
        tries.append((dict(kw, planar=False, even=False, neighbours=False), "the full shape would fold the surface here: only the outline vertices were moved, in their own directions"))
        r = None
        for k_, note in tries:
            r = round_region(cage, comp, **k_)
            folds = surface_folds(cage) if has_sub else 0
            if folds <= base:
                if note: r['note'] = note
                break
            kb.data.foreach_set('co', K0); me.update()
            r = dict(r, failed=True, folds=int(folds - base), after=None,
                     note="not shaped: the subdivided surface would cut itself. Try a smaller region, Planar off, or a gentler Shape")
        reps.append(r)
    cage.active_shape_key_index = list(me.shape_keys.key_blocks).index(kb)
    cage["qp_round_report"] = json.dumps(reps)
    return reps


def add_holding_loop(cage, face_ids, width=0.25):
    """inset the faces once (a ring of new cage faces inside the outline). This changes the cage topology (not part of
    the shape key). Object Mode. -> the face indices of the region afterwards (the old faces and the new ring)"""
    me = cage.data
    bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
    faces = [bm.faces[i] for i in face_ids]
    size = math.sqrt(max(1e-12, sum(f.calc_area() for f in faces)))
    r = bmesh.ops.inset_region(bm, faces=faces, thickness=max(1e-5, width) * size * 0.5, use_boundary=True, use_even_offset=True)
    bm.faces.index_update(); ids = [f.index for f in faces] + [f.index for f in r['faces']]          # the region keeps its outline
    bm.to_mesh(me); bm.free(); me.update()
    return ids


def needs_hold(cage, face_ids):
    """face ids (grouped) of the connected groups whose outline cannot be fitted without a holding loop: a group
    with no cage vertex inside, or made of faces that are no quads. The outline of such a group runs along n-gon
    edges with nothing inside to steer the surface between two outline vertices (a regular 8-gon cap stays about
    10 % off a circle), so it gets one ring of quads inside first"""
    me = cage.data; bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table(); out = []
    for comp in _components([bm.faces[i] for i in face_ids]):
        loops = _loops_of(bm, comp)
        if not loops: continue
        on_loop = {v for lp in loops for v in lp}
        inner = {v for f in comp for v in f.verts} - on_loop
        if not inner or any(len(f.verts) != 4 for f in comp if any(v in on_loop for v in f.verts)): out.append([f.index for f in comp])
    bm.free(); return out


def _swap_back(cage, backup):
    old = cage.data; name = old.name; cage.data = backup; old.name = name + "_discarded"; backup.name = name
    if old.users == 0: bpy.data.meshes.remove(old)


def round_with_hold(cage, face_ids, hold='AUTO', hold_width=0.25, **kw):
    """hold: 'AUTO' (a holding loop where the outline needs one), 'ON' (always), 'OFF'. -> (reports, face ids of the regions afterwards, faces added)"""
    ids = list(face_ids); n0 = len(cage.data.polygons)
    backup = cage.data.copy() if hold != 'OFF' else None
    if hold != 'OFF':
        todo = [i for grp in (needs_hold(cage, ids) if hold == 'AUTO' else [ids]) for i in grp]
        if todo: ids = sorted(set(ids) | set(add_holding_loop(cage, todo, hold_width)))
    try:
        reps = round_selection(cage, ids, **kw)
    except Exception:
        if backup is not None: _swap_back(cage, backup)
        raise
    if all(r.get('failed') for r in reps) and backup is not None and len(cage.data.polygons) != n0:
        _swap_back(cage, backup); ids = list(face_ids)                    # nothing was shaped: the holding loops go too
        for r in reps: r['note'] = r.get('note', "") + " (the holding loop was removed again)"
    elif backup is not None: bpy.data.meshes.remove(backup)
    added = len(cage.data.polygons) - n0
    for r in reps: r['holding_faces_added'] = added
    cage["qp_round_report"] = json.dumps(reps)
    return reps, ids, added
