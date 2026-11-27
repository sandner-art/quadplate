# SPDX-License-Identifier: GPL-3.0-or-later
"""v0.6 layout helpers: pattern placements, mirror twins, the SubD work surface, Merge to Hull, overlap checks.
Pure geometry / data-block helpers; the operators and live-update wiring live in __init__.py."""
import math, json, random, time
import numpy as np
import bpy, bmesh
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
from . import qp_surface as surf


# -------------------------------------------------------------------- pattern placements
def walk_axis(T, P, tri, axis, dist, step=None):
    """march along the tangent projection of a fixed world axis (re-projected every step)"""
    axis = np.asarray(axis, float); sgn = 1 if dist >= 0 else -1; dist = abs(dist)
    step = step or float(np.clip(T.edge * 1.5, 0.004, 0.04)); n = max(1, int(math.ceil(dist / step))); h = dist / n if dist else 0
    P = np.asarray(P, float)
    for _ in range(n if dist else 0):
        N = T.normal_at(P, tri); d = T.tangent(axis * sgn, N)
        if d is None: break
        loc, nr, tri, _ = T.tree.find_nearest(Vector(P + d * h)); P = np.array(loc)
    return P, tri


def signed_angle(a, b, n):
    return math.degrees(math.atan2(np.dot(np.cross(a, b), n), np.dot(a, b)))


def curve_polyline(ob):
    dg = bpy.context.evaluated_depsgraph_get(); ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        n = len(me.vertices); co = np.empty(n * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
        M = np.array(ob.matrix_world); co = co @ M[:3, :3].T + M[:3, 3]
        # order along the edges (first spline)
        adj = {}
        for e in me.edges:
            a, b = e.vertices; adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    finally:
        ev.to_mesh_clear()
    if not adj: return co
    start = next((v for v, l in adj.items() if len(l) == 1), next(iter(adj)))
    order = [start]; prev = None; cur = start
    while True:
        nxt = [v for v in adj[cur] if v != prev and v not in order[-2:]]
        if not nxt or nxt[0] == start: break
        prev, cur = cur, nxt[0]; order.append(cur)
        if len(order) > len(co): break
    return co[order]


def pattern_placements(T, frame, pat, size, target_ob, tmpl_align, tmpl_rot, custom_axis):
    """-> list of dict(P, tri, t1, scale, preset, w, h, cell). frame = (P0, tri0, N0, t1_0) of the template anchor;
    size = (w, h) of the (scaled) template panel."""
    P0, tri0, N0, t10 = frame; w, h = size
    rng = random.Random(pat.vary_seed); presets = [x.strip() for x in pat.vary_presets.split(',') if x.strip()]
    su = pat.pitch_u if pat.pitch_mode == 'PITCH' else w + pat.gap_u
    sv = pat.pitch_v if pat.pitch_mode == 'PITCH' else h + pat.gap_v
    out = []

    def t1_at(P, tri, extra=0.0):
        N = T.normal_at(P, tri)
        a = surf.align_vector(T, tmpl_align, P, tri, N, target_ob, custom_axis)
        return surf.rotate_about(a, N, tmpl_rot + extra)

    def offs(n, step, off):
        return [((k - (n - 1) / 2) if pat.centered else k) * step + off for k in range(n)]

    def walk_dir(P, tri, t1, which, dist):
        if which in ('WORLD_X', 'WORLD_Y', 'WORLD_Z'):
            return walk_axis(T, P, tri, np.eye(3)['XYZ'.index(which[-1])], dist)
        N = T.normal_at(P, tri); d = t1 if which == 'PANEL_X' else np.cross(N, t1)
        Q, tq, _ = T.walk(P, tri, d, dist); return Q, tq

    if pat.kind == 'LINEAR':
        for du in offs(pat.count, su, pat.offset_u):
            P, tri = walk_dir(P0, tri0, t10, pat.direction, du); out.append(dict(P=P, tri=tri, t1=t1_at(P, tri)))
    elif pat.kind == 'GRID':
        for iu, du in enumerate(offs(pat.count, su, pat.offset_u)):
            Pi, ti = walk_dir(P0, tri0, t10, pat.direction, du); t1i = t1_at(Pi, ti)
            other = {'PANEL_X': 'PANEL_Y', 'PANEL_Y': 'PANEL_X'}.get(pat.direction, 'PANEL_Y')
            for iv, dv in enumerate(offs(pat.count_v, sv, pat.offset_v)):
                P, tri = walk_dir(Pi, ti, t1i, other, dv)
                out.append(dict(P=P, tri=tri, t1=t1_at(P, tri), key=f"{iu},{iv}"))   # key: count changes keep the other cells
    elif pat.kind == 'RADIAL':
        if pat.radial_object and bpy.data.objects.get(pat.radial_object):
            e = bpy.data.objects[pat.radial_object].matrix_world; C = np.array(e.translation); ax = np.array(e.to_3x3().col[2])
        else:
            mw = target_ob.matrix_world; C = np.array(mw.translation); ax = np.array(mw.to_3x3().col['XYZ'.index(pat.radial_axis)])
        ax = ax / np.linalg.norm(ax); n = pat.count
        tot = pat.radial_angle; step = tot / n if abs(tot - 360.0) < 1e-6 else (tot / max(n - 1, 1))
        for k in range(n):
            a = (k - (n - 1) / 2) * step if (pat.centered and abs(tot - 360.0) > 1e-6) else k * step
            R = np.array(Matrix.Rotation(math.radians(a), 3, Vector(ax)))
            P, tri = T.nearest(C + R @ (np.asarray(P0) - C))
            N = T.normal_at(P, tri); t1 = T.tangent(R @ t10, N)
            out.append(dict(P=P, tri=tri, t1=t1 if t1 is not None else t1_at(P, tri)))
    elif pat.kind == 'CURVE':
        cob = bpy.data.objects.get(pat.curve_object)
        if cob is None or cob.type not in ('CURVE', 'MESH'): raise ValueError(f"pattern: curve object '{pat.curve_object}' not found")
        pl = curve_polyline(cob)
        if len(pl) < 2: raise ValueError("pattern: the curve has fewer than 2 points")
        seg = np.linalg.norm(np.diff(pl, axis=0), axis=1); cum = np.r_[0, np.cumsum(seg)]; L = cum[-1]
        if pat.curve_fit: ss = [(k + 0.5) * L / pat.count + pat.offset_u for k in range(pat.count)]
        else: ss = [pat.offset_u + k * su for k in range(pat.count)]
        for s_ in ss:
            if s_ < -1e-9 or s_ > L + 1e-9: continue
            i = int(np.clip(np.searchsorted(cum, s_) - 1, 0, len(seg) - 1)); f = (s_ - cum[i]) / max(seg[i], 1e-12)
            Q = pl[i] + (pl[i + 1] - pl[i]) * f; tang = pl[i + 1] - pl[i]
            P, tri = T.nearest(Q); N = T.normal_at(P, tri); t1 = T.tangent(tang, N)
            if t1 is None: t1 = t1_at(P, tri)
            else: t1 = surf.rotate_about(t1, N, tmpl_rot)
            out.append(dict(P=P, tri=tri, t1=t1))
    elif pat.kind in ('TRIANGLE', 'HEX', 'RING', 'POINTS'):
        # v0.8: symmetric clusters (tailpipes, vents, studs) laid out in the anchor's surface frame
        def at_off(du, dv):
            Pi, ti = (walk_dir(P0, tri0, t10, 'PANEL_X', du) if abs(du) > 1e-9 else (P0, tri0))
            if abs(dv) > 1e-9:
                Pi, ti = walk_dir(Pi, ti, t1_at(Pi, ti), 'PANEL_Y', dv)
            return Pi, ti
        offs_xy = []
        rowh = sv if pat.pitch_mode == 'PITCH' else su * math.sqrt(3) / 2
        if pat.kind == 'TRIANGLE':
            n = pat.count
            for r in range(n):
                y = ((n - 1) / 2 - r) * rowh if pat.centered else -r * rowh
                for i in range(r + 1): offs_xy.append(((i - r / 2) * su, y, f"t{r},{i}"))
        elif pat.kind == 'HEX':
            for j in range(pat.count_v):
                for i in range(pat.count):
                    x = (i - (pat.count - 1) / 2 if pat.centered else i) * su + (su / 2 if j % 2 else 0.0)
                    y = (j - (pat.count_v - 1) / 2 if pat.centered else j) * rowh
                    offs_xy.append((x, y, f"h{i},{j}"))
        elif pat.kind == 'RING':
            R_ = pat.ring_radius
            for i in range(pat.count):
                a = math.radians(pat.ring_start + 360.0 * i / pat.count)
                offs_xy.append((R_ * math.cos(a), R_ * math.sin(a), f"r{i}"))
            if pat.ring_center: offs_xy.append((0.0, 0.0, "rc"))
        else:
            pob = bpy.data.objects.get(pat.points_object) if pat.points_object else None
            if pob is not None:
                pts = [pob.matrix_world @ v.co for v in pob.data.vertices] if pob.type == 'MESH' else [c.matrix_world.translation for c in pob.children]
                if not pts: raise ValueError(f"pattern: '{pob.name}' has no vertices / children to use as points")
                for i, q in enumerate(pts):
                    P, tri = T.nearest(np.array(q)); out.append(dict(P=P, tri=tri, t1=t1_at(P, tri), key=f"o{i}"))
            else:
                for i, it in enumerate([x for x in pat.points_text.replace('\n', ';').split(';') if x.strip()]):
                    try: xs, ys = [float(v) for v in it.split(',')[:2]]
                    except ValueError: raise ValueError(f"pattern points: cannot read '{it.strip()}' (use x,y; x,y in metres)")
                    offs_xy.append((xs, ys, f"p{i}"))
        for x, y, key in offs_xy:
            x += pat.offset_u; y += pat.offset_v
            P, tri = at_off(x, y); out.append(dict(P=P, tri=tri, t1=t1_at(P, tri), key=key))
    elif pat.kind == 'FILL':
        faces = json.loads(pat.fill_faces or "[]")
        if not faces: raise ValueError("pattern: no faces stored (select faces on the target in Edit Mode and use Fill Selection)")
        nN, nM = max(1, pat.fill_n), max(1, pat.fill_m)
        for f in faces:
            for i in range(nN):
                for j in range(nM):
                    s0, s1, t0, t1_ = i / nN, (i + 1) / nN, j / nM, (j + 1) / nM
                    sc, tc = (s0 + s1) / 2, (t0 + t1_) / 2
                    try:
                        P, tri = T.point_from_st(f, sc, tc)
                        # v0.6: the narrowest row / column (cells are rarely rectangles) so the panel fits the cell
                        ls_ = lambda tv: sum(np.linalg.norm(T.point_from_st(f, s0 + (s1 - s0) * (k + 1) / 6, tv)[0] - T.point_from_st(f, s0 + (s1 - s0) * k / 6, tv)[0]) for k in range(6))
                        lt_ = lambda sv: sum(np.linalg.norm(T.point_from_st(f, sv, t0 + (t1_ - t0) * (k + 1) / 6)[0] - T.point_from_st(f, sv, t0 + (t1_ - t0) * k / 6)[0]) for k in range(6))
                        e_t, e_s = 0.15 * (t1_ - t0), 0.15 * (s1 - s0)
                        cw = min(ls_(t0 + e_t), ls_(tc), ls_(t1_ - e_t)); ch = min(lt_(s0 + e_s), lt_(sc), lt_(s1 - e_s))
                    except ValueError:
                        continue
                    N = T.normal_at(P, tri); t1 = T.tangent(T.param_dir(P, tri, 'S'), N)
                    if t1 is None: continue
                    t1 = surf.rotate_about(t1, N, tmpl_rot)
                    out.append(dict(P=P, tri=tri, t1=t1, w=max(cw - pat.gap_u, 0.02), h=max(ch - pat.gap_v, 0.02),
                                    cell=(int(f), s0, s1, t0, t1_)))
    else:
        raise ValueError(f"unknown pattern kind {pat.kind}")
    # variation (seeded)
    for k, d in enumerate(out):
        d['preset'] = (presets[k % len(presets)] if pat.vary_mode == 'CYCLE' else rng.choice(presets)) if presets else None
        d['scale'] = 1.0 + pat.size_jitter * rng.uniform(-1, 1)
        if pat.rot_jitter:
            N = T.normal_at(d['P'], d['tri']); d['t1'] = surf.rotate_about(d['t1'], N, pat.rot_jitter * rng.uniform(-1, 1))
    return out


# -------------------------------------------------------------------- mirror twins (geometric)
def mirror_mesh_copy(src_ob, M_world, name):
    """baked mirror copy of an object's mesh (world-space matrix M_world), normals flipped back outward"""
    me = src_ob.data.copy(); me.name = name
    me.transform(src_ob.matrix_world); me.transform(M_world)
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.reverse_faces(bm, faces=bm.faces[:]); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me)
    for m in src_ob.modifiers:
        if m.type in ('BEVEL', 'WEIGHTED_NORMAL', 'SUBSURF'):
            nm = ob.modifiers.new(m.name, m.type)
            for pr in m.bl_rna.properties:
                if not pr.is_readonly and pr.identifier not in ('name', 'type'):
                    try: setattr(nm, pr.identifier, getattr(m, pr.identifier))
                    except Exception: pass
    ob.color = src_ob.color
    return ob


def mirrored_faces(base, faces, axes, tol=1e-4):
    """face indices on base mirrored across its local planes (by face centre); None if not all found"""
    me = base.data; kd = KDTree(len(me.polygons))
    for p in me.polygons: kd.insert(p.center, p.index)
    kd.balance(); out = []
    for i in faces:
        c = me.polygons[i].center.copy()
        for a in axes: c['XYZ'.index(a)] *= -1
        co, j, d = kd.find(c)
        if d > tol * max(1.0, base.dimensions.length): return None
        out.append(j)
    return out


# -------------------------------------------------------------------- SubD work surface
def realise(target, level, limit=True):
    """evaluated copy of a SubD target at 'level' as a new mesh (local coords) with cage attributes"""
    T0 = time.perf_counter()
    me0 = target.data.copy(); nf = len(me0.polygons)
    fa = me0.attributes.new("qp_cage_face", 'INT', 'FACE'); fa.data.foreach_set('value', np.arange(nf, dtype=np.int32))
    ls = np.empty(nf, np.int32); lt = np.empty(nf, np.int32); me0.polygons.foreach_get('loop_start', ls); me0.polygons.foreach_get('loop_total', lt)
    st = np.zeros((len(me0.loops), 2), np.float32); quad = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    for s, n in zip(ls, lt):
        if n == 4: st[s:s + 4] = quad
        else:
            a = 2 * np.pi * np.arange(n) / n; st[s:s + n] = np.stack([0.5 + 0.5 * np.cos(a), 0.5 + 0.5 * np.sin(a)], -1)
    sa = me0.attributes.new("qp_cage_st", 'FLOAT2', 'CORNER'); sa.data.foreach_set('vector', st.ravel())
    tmp = target.copy(); tmp.data = me0; tmp.parent = None; tmp.matrix_world = target.matrix_world.copy()
    sm = surf.subsurf_mod(tmp)
    if sm is not None:
        sm.levels = level; sm.show_viewport = True
        if limit: sm.use_limit_surface = True
    bpy.context.scene.collection.objects.link(tmp)
    try:
        dg = bpy.context.evaluated_depsgraph_get(); dg.update()
        me = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    finally:
        bpy.data.objects.remove(tmp, do_unlink=True); bpy.data.meshes.remove(me0)
    return me, (time.perf_counter() - T0) * 1000


def work_surface_of(target):
    for o in bpy.data.objects:
        if o.get("qp_work_of") == target.name and o.type == 'MESH': return o
    return None


def face_cells(me):
    """per face: (cage face, s centre, t centre) of a realised work surface"""
    fa = me.attributes.get("qp_cage_face"); sa = me.attributes.get("qp_cage_st")
    nf = len(me.polygons); f = np.empty(nf, np.int32); fa.data.foreach_get('value', f)
    s = np.empty(len(me.loops) * 2, np.float32); sa.data.foreach_get('vector', s); s = s.reshape(-1, 2)
    ls = np.empty(nf, np.int32); lt = np.empty(nf, np.int32); me.polygons.foreach_get('loop_start', ls); me.polygons.foreach_get('loop_total', lt)
    c = np.add.reduceat(s, ls) / lt[:, None]
    return f, c


def faces_in_cells(me, cells):
    """work-surface face indices inside cage cells [(face, s0, s1, t0, t1), ...]"""
    f, c = face_cells(me); out = []
    for (cf, s0, s1, t0, t1) in cells:
        m = (f == cf) & (c[:, 0] > s0) & (c[:, 0] < s1) & (c[:, 1] > t0) & (c[:, 1] < t1)
        out += np.flatnonzero(m).tolist()
    return sorted(set(out))


def update_work_surface(ws, target, level=None):
    """re-realise after a cage edit: same topology -> positions only (stitched panels keep their face attributes)"""
    level = ws.get("qp_level", 3) if level is None else level
    me, ms = realise(target, level)
    old = ws.data; same = len(me.vertices) == len(old.vertices) and len(me.polygons) == len(old.polygons)
    if same:
        co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co)
        old.vertices.foreach_set('co', co); old.update(); bpy.data.meshes.remove(me)
    else:
        keep = [(a.name, a.domain) for a in old.attributes if a.name.startswith("qp_patch_")]
        me.name = old.name + "_new"; ws.data = me
        for m in old.materials: me.materials.append(m)
        bpy.data.meshes.remove(old) if old.users == 0 else None
    ws.matrix_world = target.matrix_world.copy()
    ws["qp_level"] = level; ws["qp_realise_ms"] = round(ms, 1)
    return same, ms


def ensure_work_surface(target, level, name=None):
    ws = work_surface_of(target)
    if ws is not None:
        if ws.get("qp_level") != level: update_work_surface(ws, target, level)
        return ws, False
    me, ms = realise(target, level)
    me.name = (name or target.name + "_QPSurf")
    ws = bpy.data.objects.new(me.name, me); ws.matrix_world = target.matrix_world.copy()
    for c in target.users_collection: c.objects.link(ws)
    ws["qp_work_of"] = target.name; ws["qp_level"] = level; ws["qp_realise_ms"] = round(ms, 1)
    ws["sp_role"] = "work_surface"
    if "qp_prev_display" not in target: target["qp_prev_display"] = target.display_type
    target.display_type = 'WIRE'; target.hide_render = True
    return ws, True


# -------------------------------------------------------------------- overlaps
def _world_bvh(ob, dg):
    """world BVH of the object's own mesh data (v0.6: modifiers ignored - bevels only round edges, ~5x faster)"""
    import numpy as np
    me = ob.data if ob.type == 'MESH' else None
    if me is None or not len(me.vertices): return None, None
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3).astype(np.float64)
    M = np.array(ob.matrix_world); co = co @ M[:3, :3].T + M[:3, 3]
    lt = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", lt)
    ls = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_start", ls)
    lc = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_total", lc)
    polys = [tuple(lt[a:a + c]) for a, c in zip(ls.tolist(), lc.tolist())]
    lo = Vector(co.min(0).tolist()); hi = Vector(co.max(0).tolist())
    return BVHTree.FromPolygons(co.tolist(), polys), (lo, hi)


def find_overlaps(objs, pad=0.0):
    """pairs (a, b) of objects whose surfaces intersect (BVH overlap, bbox prefilter)"""
    dg = bpy.context.evaluated_depsgraph_get(); data = []
    for o in objs:
        t, bb = _world_bvh(o, dg)
        if t is not None: data.append((o, t, bb))
    pairs = []
    for i in range(len(data)):
        a, ta, (la, ha) = data[i]
        for j in range(i + 1, len(data)):
            b, tb, (lb, hb) = data[j]
            if any(ha[k] + pad < lb[k] or hb[k] + pad < la[k] for k in range(3)): continue
            if ta.overlap(tb): pairs.append((a.name, b.name))
    return pairs


# -------------------------------------------------------------------- Merge to Hull
def merge_to_hull(context, target, stitched, shells, base=None, level=3, subd_levels=1, include_parts=True, name=None):
    """Generated (non-destructive) hull: base surface (work surface, or the SubD target realised at 'level', or the
    plain base mesh) with the stitched panels' faces removed and the panels welded onto the border loops; panels
    that are closed solids (raised placed panels, mirrors, pattern items) are added as separate shells.
    Returns (object, report)."""
    t0 = time.perf_counter()
    name = name or target.name + "_Hull"
    old = bpy.data.objects.get(name)
    tmp_objs = []
    if base is None:
        if surf.subsurf_mod(target) is not None:
            me, _ = realise(target, level)
        else:
            me = target.data.copy()
        bob = bpy.data.objects.new(name + "_tmp", me); bob.matrix_world = target.matrix_world.copy()
    else:
        bob = bpy.data.objects.new(name + "_tmp", base.data.copy()); bob.matrix_world = base.matrix_world.copy()
    context.scene.collection.objects.link(bob); tmp_objs.append(bob)
    # delete the faces under stitched panels
    dele = set()
    for o in stitched:
        dele |= set(json.loads(o.get("qp_patch_faces", "[]")))
    me = bob.data
    if dele:
        bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[i] for i in sorted(dele) if i < len(bm.faces)], context='FACES')
        bm.to_mesh(me); bm.free()
    for a in [a.name for a in me.attributes if a.name.startswith("qp_")]:
        try: me.attributes.remove(me.attributes[a])
        except Exception: pass
    nb = len(me.vertices)
    copies = []
    def add_copy(o):
        c = o.copy(); c.data = o.data.copy(); c.parent = None; c.matrix_world = o.matrix_world.copy()
        c.modifiers.clear(); context.scene.collection.objects.link(c); copies.append(c); tmp_objs.append(c)
    for o in stitched: add_copy(o)
    n_stitched_verts = 0
    for o in shells:
        add_copy(o)
        if include_parts:
            for ch in o.children_recursive:
                if ch.type == 'MESH': add_copy(ch)
    for o in context.view_layer.objects: o.select_set(False)
    if copies:
        with context.temp_override(active_object=bob, object=bob, selected_objects=[bob] + copies,
                                   selected_editable_objects=[bob] + copies):
            bpy.ops.object.join()
    me = bob.data
    # weld: panel verts lying on remaining base verts (border loops) + panel/panel coincident borders
    bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
    bidx = [i for i in range(nb) if bm.verts[i].is_boundary]       # open border loops left by the deleted faces
    kd = KDTree(max(1, len(bidx)))
    for i in bidx: kd.insert(bm.verts[i].co, i)
    kd.balance(); tmap = {}
    scale = max(target.dimensions.length, 1.0); tol = 1e-5 * scale
    if bidx:
        for v in bm.verts[nb:]:
            if not v.is_boundary: continue
            co, i, d = kd.find(v.co)
            if d is not None and d < tol: tmap[v] = bm.verts[i]
    if tmap: bmesh.ops.weld_verts(bm, targetmap=tmap)
    welded = len(tmap)
    # adjacent stitched panels whose shared border lost all base faces: weld panel to panel
    bm.verts.ensure_lookup_table()
    loose = [v for v in bm.verts if v.is_boundary]
    nb0 = len(bm.verts)
    if loose: bmesh.ops.remove_doubles(bm, verts=loose, dist=tol)
    welded_pp = nb0 - len(bm.verts)
    bm.to_mesh(me); bm.free(); me.update()
    for p in me.polygons: p.use_smooth = True
    bob.name = name + "_new"; me.name = name
    if old is not None:
        oldme = old.data; old.data = me; bpy.data.objects.remove(bob, do_unlink=True)
        if oldme.users == 0: bpy.data.meshes.remove(oldme)
        res = old
    else:
        bob.name = name; res = bob
        for c in list(res.users_collection): c.objects.unlink(res)
        for c in target.users_collection: c.objects.link(res)
    res.modifiers.clear()
    if subd_levels > 0:
        m = res.modifiers.new("Subdivision", 'SUBSURF'); m.levels = m.render_levels = subd_levels
    res["qp_hull_of"] = target.name; res["sp_role"] = "merged_hull"
    rep = dict(stitched=len(stitched), shells=len(shells), welded_verts=welded, welded_panel_panel=welded_pp, deleted_faces=len(dele),
               ms=round((time.perf_counter() - t0) * 1000, 1))
    return res, rep
