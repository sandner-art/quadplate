# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Dan Sandner (https://github.com/sandner-art/quadplate)
"""v0.12 Custom Mesh panel type: place your own modelled mesh like a built-in panel (surface, patterns, mirror, follow).

Source      - any mesh object, modelled flat: footprint in its local XY, +Z = height above the surface, origin = anchor.
              Its modifiers and object scale are applied; UVs, materials, sharp edges and vertex groups are kept.
Fit         - True Size (as modelled), or Fit to Width x Height (the XY bounding box is centred and scaled; Z is kept).
Conform     - RIGID:   the whole mesh keeps its shape on the surface frame at the anchor.
              CONFORM: every vertex is mapped onto the surface (x, y along the surface, z along the normal).
              MIXED:   rigid parts keep their shape, each on the surface frame under its own centre; the rest conforms.
                       Rigid parts come from a vertex group (weight 1 = rigid, 0 = conforms, in between = blend) or
                       from loose parts (every shell except the main one).
Seat        - for rigid parts that are whole shells, and for the whole mesh in RIGID:
              SKIRT:  lifted until nothing digs in; an open bottom border gets a ring of quads down to the surface,
                      a closed bottom has its base vertices dropped onto the surface (the walls get longer).
              SUNK:   lowered until the whole base touches (the rest goes into the surface).
              CENTRE: left where the frame puts it (gaps and embedding are only reported).
Density     - splits every face into quads (Simple subdivision), so the conforming part can follow the curvature; a source
              with triangles / n-gons becomes all quads at Density 1.
Report      - body["qp_type"]: islands, seat numbers (largest gap / embed before the seat), edge stretch of the conforming
              part, and the validity check of the result next to that of the source (qp_lines.check)."""
import json, math, time
import numpy as np
import bpy, bmesh
from mathutils import Vector, Matrix

from . import qp_lines as ql

CONFORM_ITEMS = [('MIXED', "Rigid Selection", "rigid parts (vertex group or loose parts) keep their shape, the rest follows the surface"),
                 ('CONFORM', "Full Conform", "every vertex follows the surface"),
                 ('RIGID', "Rigid", "the whole mesh keeps its shape")]
RIGID_FROM_ITEMS = [('AUTO', "Auto", "the vertex group if the source has it, otherwise loose parts"),
                    ('GROUP', "Vertex Group", "weight 1 = rigid, 0 = conforms, in between = blend"),
                    ('LOOSE', "Loose Parts", "every separate shell except the main one (largest footprint) is rigid")]
FRAME_ITEMS = [('ISLAND', "Own Centre", "every rigid part stands on the surface under its own centre (bolts stay upright on the surface)"),
               ('PANEL', "Panel Anchor", "all rigid parts share the frame at the panel anchor (they keep their arrangement)")]
FIT_ITEMS = [('TRUE', "True Size", "as modelled (object scale applied); the source origin is the anchor"),
             ('FIT', "Fit to Width x Height", "the XY bounding box is centred on the anchor and scaled to the panel size; heights are kept")]
SEAT_ITEMS = [('SKIRT', "Skirt", "lift until nothing digs in, then close the gap down to the surface"),
              ('SUNK', "Sunk", "lower until the whole base touches the surface"),
              ('CENTRE', "Centre", "leave the part where its frame puts it")]

_CACHE = {}


class FlatWrap:
    """no surface: the mesh is placed as modelled at 'origin' (flat panels, tests)"""
    kind = "flat"

    def __init__(self, origin=(0.0, 0.0, 0.0)):
        self.o = np.asarray(origin, np.float64)

    def map_many(self, P, return_normals=False):
        P = np.asarray(P, np.float64).reshape(-1, 3); out = P + self.o
        return (out, np.tile(np.array([0.0, 0.0, 1.0]), (len(P), 1))) if return_normals else out

    def __call__(self, v):
        return Vector(self.map_many(np.array([[v[0], v[1], v[2]]]))[0])


def _map(wrap, P):
    P = np.asarray(P, np.float64).reshape(-1, 3)
    if len(P) == 0: return np.zeros((0, 3))
    if hasattr(wrap, 'map_many'): return np.asarray(wrap.map_many(P), np.float64)
    return np.array([tuple(wrap((float(p[0]), float(p[1]), float(p[2])))) for p in P], np.float64)


def _frame_at(wrap, cx, cy, eps):
    """surface point and orthonormal frame (t1 = panel +X, t2 = panel +Y, n) under the flat point (cx, cy)"""
    Q = _map(wrap, [(cx, cy, 0.0), (cx + eps, cy, 0.0), (cx - eps, cy, 0.0), (cx, cy + eps, 0.0), (cx, cy - eps, 0.0), (cx, cy, eps)])
    S = Q[0]; d1 = Q[1] - Q[2]; d2 = Q[3] - Q[4]; up = Q[5] - Q[0]
    n = np.cross(d1, d2); ln = np.linalg.norm(n)
    if ln < 1e-14: n = up; ln = np.linalg.norm(n)
    n = n / max(ln, 1e-30)
    if np.dot(n, up) < 0: n = -n
    t1 = d1 - n * np.dot(d1, n); l1 = np.linalg.norm(t1)
    if l1 < 1e-14: t1 = np.cross(d2, n); l1 = np.linalg.norm(t1)
    t1 = t1 / max(l1, 1e-30); t2 = np.cross(n, t1)
    return S, t1, t2, n


def _signature(src, density, group):
    me = src.data; nv = len(me.vertices)
    co = np.empty(nv * 3, np.float32); me.vertices.foreach_get('co', co)
    w = 0.0
    vg = src.vertex_groups.get(group) if group else None
    if vg is not None:
        gi = vg.index
        for v in me.vertices:
            for g in v.groups:
                if g.group == gi: w += g.weight * (1 + (v.index % 97))
    mods = tuple((m.type, m.name, m.show_viewport) for m in src.modifiers)
    return (nv, len(me.polygons), len(me.loops), hash(co.tobytes()), round(w, 5), tuple(round(s, 6) for s in src.scale), density, mods,
            tuple(m.name if m else "" for m in me.materials))


def load_source(src, density=0, group="qp_rigid"):
    """the source as shown (modifiers applied), split 'density' times into quads, object scale applied -> a cached Mesh
    (do not change it) and the index of the rigid vertex group in it (-1 = none)"""
    if src is None or src.type != 'MESH': raise ValueError("Custom Mesh: pick a mesh object as the Source")
    if src.mode == 'EDIT': src.update_from_editmode()
    if len(src.data.polygons) == 0: raise ValueError(f"Custom Mesh: source '{src.name}' has no faces")
    sig = _signature(src, density, group); hit = _CACHE.get(src.name)
    if hit is not None and hit[0] == sig and hit[1] in bpy.data.meshes:
        return bpy.data.meshes[hit[1]], hit[2]
    if hit is not None and hit[1] in bpy.data.meshes and bpy.data.meshes[hit[1]].users == 0: bpy.data.meshes.remove(bpy.data.meshes[hit[1]])
    tmp = src.copy(); tmp.parent = None; tmp.matrix_world = Matrix.Identity(4); tmp.hide_viewport = False
    if density > 0:
        m = tmp.modifiers.new("QP Density", 'SUBSURF'); m.subdivision_type = 'SIMPLE'; m.levels = int(density); m.show_viewport = True
    bpy.context.scene.collection.objects.link(tmp)
    try:
        dg = bpy.context.evaluated_depsgraph_get(); dg.update()
        me = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    finally:
        bpy.data.objects.remove(tmp, do_unlink=True)
    me.name = "QP_CustomSrc_" + src.name
    sc = Matrix.Diagonal((src.scale[0], src.scale[1], src.scale[2], 1.0))
    if any(abs(s_ - 1.0) > 1e-9 for s_ in src.scale): me.transform(sc)
    if src.scale[0] * src.scale[1] * src.scale[2] < 0: me.flip_normals()
    vg = src.vertex_groups.get(group) if group else None
    gi = vg.index if vg is not None else -1
    if len(_CACHE) > 32: _CACHE.clear()
    _CACHE[src.name] = (sig, me.name, gi)
    return me, gi


def source_extent(src):
    """largest XY half-size x 2 of the source as modelled (object scale applied), for the surface wrap"""
    try:
        me = src.data; n = len(me.vertices); co = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3) * np.asarray(src.scale, np.float32)
        return float(2.0 * np.abs(co[:, :2]).max()) if n else 0.0
    except Exception:
        return 0.0


def _components(nv, edges):
    par = np.arange(nv)

    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb: par[ra] = rb
    return np.fromiter((find(i) for i in range(nv)), np.int64, nv)


def build_mesh(src, wrap, opts, name="QP_Custom"):
    """-> (new Mesh in world space, info dict). opts: conform, rigid_from, group, frame, fit, width, height, seat, sink,
    density, blend_min (weights at or above it count as a rigid island; default 0.5)"""
    T0 = time.perf_counter()
    conform = opts.get('conform', 'MIXED'); seat = opts.get('seat', 'SKIRT'); sink = max(0.0, float(opts.get('sink', 0.001)))
    src_me, gi = load_source(src, int(opts.get('density', 0)), opts.get('group', "qp_rigid"))
    bm = bmesh.new(); bm.from_mesh(src_me)
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    nv = len(bm.verts)
    V = np.array([tuple(v.co) for v in bm.verts], np.float64).reshape(-1, 3)
    E = [(e.verts[0].index, e.verts[1].index) for e in bm.edges]
    src_faces = [tuple(v.index for v in f.verts) for f in bm.faces]
    src_check = ql.check(V, src_faces, None, isect=True, parts_may_overlap=True); src_check.pop('bad_faces', None)
    comp = _components(nv, E)
    # ---- fit
    lo = V[:, :2].min(0); hi = V[:, :2].max(0); size = np.maximum(hi - lo, 1e-9); sx = sy = 1.0; cen = np.zeros(2)
    fit = opts.get('fit', 'TRUE') == 'FIT'
    if fit:
        cen = (lo + hi) * 0.5; sx = float(opts['width']) / size[0]; sy = float(opts['height']) / size[1]
    F = V.copy(); F[:, 0] = (V[:, 0] - cen[0]) * sx; F[:, 1] = (V[:, 1] - cen[1]) * sy
    # ---- rigid weights
    r = np.zeros(nv); how = 'none'; notes = []
    dl = bm.verts.layers.deform.active
    wgt = np.array([v[dl].get(gi, 0.0) if (dl is not None and gi >= 0) else 0.0 for v in bm.verts]) if gi >= 0 else np.zeros(nv)
    roots = np.unique(comp)
    if conform == 'RIGID': r[:] = 1.0; how = 'whole mesh'
    elif conform == 'MIXED':
        rf = opts.get('rigid_from', 'AUTO')
        if rf == 'GROUP' or (rf == 'AUTO' and wgt.max(initial=0.0) > 0.0):
            if gi < 0: raise ValueError(f"Custom Mesh: source '{src.name}' has no vertex group '{opts.get('group', 'qp_rigid')}' (Rigid From = Vertex Group)")
            r = np.clip(wgt, 0.0, 1.0); how = 'vertex group'
        else:
            if len(roots) < 2: notes.append("the source is one shell and has no rigid vertex group: nothing is rigid")
            else:
                area = {}
                for c in roots:
                    m = comp == c; d = F[m][:, :2].max(0) - F[m][:, :2].min(0); area[c] = (float(d[0] * d[1]), int(m.sum()))
                main = max(area, key=lambda c: area[c]); r[comp != main] = 1.0
            how = 'loose parts'
    rmin = float(opts.get('blend_min', 0.5)); solid = r >= rmin
    # ---- islands: connected rigid vertices
    isl = np.full(nv, -1, np.int64); islands = []
    if conform == 'RIGID':
        if solid.any(): isl[:] = 0; islands.append(dict(verts=np.arange(nv), whole=True))
    elif solid.any():
        icomp = _components(nv, [(a, b) for a, b in E if solid[a] and solid[b]])
        for c in np.unique(icomp[solid]):
            vs = np.flatnonzero(solid & (icomp == c)); isl[vs] = len(islands)
            whole = bool(np.all(r[comp == comp[vs[0]]] >= rmin))             # the island is its whole shell
            islands.append(dict(verts=vs, whole=whole))
        # blend vertices (0 < r < rmin) take the frame of the island they are connected to
        adj = [[] for _ in range(nv)]
        for a, b in E: adj[a].append(b); adj[b].append(a)
        front = [int(i) for i in np.flatnonzero(isl >= 0)]
        while front:
            nxt = []
            for a in front:
                for b in adj[a]:
                    if isl[b] < 0 and r[b] > 0.0: isl[b] = isl[a]; nxt.append(b)
            front = nxt
        r[(isl < 0)] = 0.0
    # ---- rigid parts under Fit keep their shape: scaled evenly about their own centre
    span = float(max(size[0] * sx, size[1] * sy)); eps = max(1e-4, 0.002 * span); u_fit = min(sx, sy)
    for I in islands:
        vs = I['verts']
        if fit and I['whole'] and conform != 'RIGID' and abs(sx - sy) > 1e-9:
            c0 = (V[vs][:, :2].min(0) + V[vs][:, :2].max(0)) * 0.5; c1 = np.array([(c0[0] - cen[0]) * sx, (c0[1] - cen[1]) * sy])
            F[vs, 0] = c1[0] + (V[vs, 0] - c0[0]) * u_fit; F[vs, 1] = c1[1] + (V[vs, 1] - c0[1]) * u_fit
    # ---- sink the base of what lies on the surface
    zmin_all = float(F[:, 2].min()); ztol = max(1e-5, 1e-4 * span)
    Fz = F.copy(); base_c = np.zeros(nv, bool)
    for c in roots:
        m = comp == c
        if F[m, 2].min() <= zmin_all + ztol: base_c |= m & (F[:, 2] <= zmin_all + ztol)
    Fz[base_c, 2] -= sink
    # ---- positions
    C = _map(wrap, Fz)                                        # everything conformed
    W = C.copy(); seat_info = []; skirt_rings = []; dropped = 0
    fpan = _frame_at(wrap, 0.0, 0.0, eps)
    bm.verts.index_update(); bm.faces.index_update()
    for k, I in enumerate(islands):
        vs = np.flatnonzero(isl == k) if conform != 'RIGID' else I['verts']
        core = I['verts']
        if conform == 'RIGID' or opts.get('frame', 'ISLAND') == 'PANEL':
            S, t1, t2, n = fpan; c = np.zeros(2)
        else:
            c = (F[core][:, :2].min(0) + F[core][:, :2].max(0)) * 0.5
            S, t1, t2, n = _frame_at(wrap, float(c[0]), float(c[1]), eps)
        R = S + (F[vs, 0:1] - c[0]) * t1 + (F[vs, 1:2] - c[1]) * t2 + F[vs, 2:3] * n
        info = dict(verts=int(len(core)), whole=I['whole'], seat='blend' if not I['whole'] else seat, gap=0.0, embed=0.0, shift=0.0)
        if I['whole']:
            zb = float(F[core, 2].min()); loc = {int(v): i for i, v in enumerate(vs)}
            bverts = core[F[core, 2] <= zb + ztol]
            Cb = _map(wrap, F[bverts])                                    # where the surface puts these base points
            e = ((R[[loc[int(v)] for v in bverts]] - Cb) @ n)             # > 0 floats above the surface, < 0 digs in
            info['gap'] = round(float(max(0.0, e.max())), 6); info['embed'] = round(float(max(0.0, -e.min())), 6)
            shift = 0.0
            if seat == 'SUNK': shift = -float(e.max()) - sink
            elif seat == 'SKIRT': shift = -float(min(0.0, e.min()))
            R = R + n * shift; info['shift'] = round(shift, 6)
            if seat == 'SKIRT':
                bset = set(int(v) for v in bverts)
                ring = [e_ for e_ in bm.edges if len(e_.link_faces) == 1 and e_.verts[0].index in bset and e_.verts[1].index in bset]
                target = _map(wrap, np.c_[F[bverts, 0], F[bverts, 1], np.full(len(bverts), zb - sink)])
                tmap = {int(v): target[i] for i, v in enumerate(bverts)}
                if ring: skirt_rings.append((ring, tmap)); info['skirt'] = 'ring'; info['skirt_edges'] = len(ring)
                else:
                    for v in bverts: R[loc[int(v)]] = tmap[int(v)]
                    dropped += len(bverts); info['skirt'] = 'base dropped'
        rr = r[vs][:, None]
        W[vs] = (1.0 - rr) * C[vs] + rr * R
        seat_info.append(info)
    for v in bm.verts: v.co = W[v.index]
    # ---- skirt rings: a row of quads from the open bottom border down to the surface
    n_skirt = 0
    for ring, tmap in skirt_rings:
        new = {}
        for e_ in ring:
            f = e_.link_faces[0]; l = next(l_ for l_ in f.loops if l_.edge is e_)
            a = l.vert; b = l.link_loop_next.vert
            for v in (a, b):
                if v.index not in new:
                    if np.linalg.norm(tmap[v.index] - np.asarray(v.co)) < 1e-7: new[v.index] = None
                    else: new[v.index] = bm.verts.new(tuple(tmap[v.index]))
            if new[a.index] is None or new[b.index] is None: continue
            try:
                nf = bm.faces.new((b, a, new[a.index], new[b.index])); nf.material_index = f.material_index; nf.smooth = f.smooth; n_skirt += 1
            except ValueError:
                pass
    bm.normal_update()
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    P = np.array([tuple(v.co) for v in bm.verts], np.float64).reshape(-1, 3)
    faces = [tuple(v.index for v in f.verts) for f in bm.faces]
    bm.free()
    for m in src.data.materials: me.materials.append(m)
    me.update()
    # ---- report
    chk = ql.check(P, faces, None, isect=True, parts_may_overlap=True); bad = chk.pop('bad_faces', [])
    stretch = None
    soft = r < 1.0
    ea = np.array([a for a, b in E], np.int64); eb = np.array([b for a, b in E], np.int64)
    if len(ea):
        m = soft[ea] | soft[eb]
        if m.any():
            l0 = np.linalg.norm(Fz[ea[m]] - Fz[eb[m]], axis=1); l1 = np.linalg.norm(W[ea[m]] - W[eb[m]], axis=1); ok = l0 > 1e-9
            if ok.any():
                d = l1[ok] / l0[ok] - 1.0
                stretch = dict(mean_pct=round(float(np.abs(d).mean()) * 100, 3), max_pct=round(float(np.abs(d).max()) * 100, 3), edges=int(ok.sum()))
    whole = [s for s in seat_info if s['whole']]
    info = dict(type='CUSTOM', source=src.name, conform=conform, rigid_from=how, fit='FIT' if fit else 'TRUE',
                scale=[round(sx, 5), round(sy, 5)], size=[round(float(size[0] * sx), 5), round(float(size[1] * sy), 5)],
                density=int(opts.get('density', 0)), verts=int(len(P)), faces=len(faces), shells=int(len(roots)),
                islands=len(islands), rigid_shells=len(whole), blend_islands=len(islands) - len(whole),
                seat=seat if whole else None, max_gap=max([s['gap'] for s in whole], default=0.0), max_embed=max([s['embed'] for s in whole], default=0.0),
                skirt_quads=n_skirt, base_dropped=dropped, stretch=stretch, check=chk, src_check=src_check,
                valid=chk['valid'], src_valid=src_check['valid'], warnings=notes, ms=round((time.perf_counter() - T0) * 1000, 1))
    if not chk['valid']:
        intro = [p for p in chk['problems']]
        info['warnings'] = notes + [("result NOT valid: " if src_check['valid'] else "result NOT valid (the source is not valid either): ") + "; ".join(intro)
                                    + ("; the faces are large for this curvature: raise Density, or make the panel smaller" if src_check['valid'] and conform != 'RIGID' else "")]
    if chk['pct_quad'] < 100.0: info['warnings'] = info['warnings'] + [f"{chk['tris']} triangles / {chk['ngons']} n-gons from the source: Density 1 splits everything into quads"]
    return me, info, bad


def custom_opts(t, p):
    return dict(conform=getattr(t, 'custom_conform', 'MIXED'), rigid_from=getattr(t, 'custom_rigid_from', 'AUTO'),
                group=getattr(t, 'custom_group', "qp_rigid") or "qp_rigid", frame=getattr(t, 'custom_frame', 'ISLAND'),
                fit=getattr(t, 'custom_fit', 'TRUE'), width=p.width, height=p.height, seat=getattr(t, 'custom_seat', 'SKIRT'),
                sink=float(getattr(t, 'custom_sink', 0.001)), density=int(getattr(t, 'custom_density', 0)))


def build_custom(t, p, name, coll, wrap, kw):
    src = bpy.data.objects.get(getattr(t, 'custom_source', ""))
    if src is None: raise ValueError("Custom Mesh: pick the Source object (a mesh modelled flat in XY, +Z up, origin = anchor)")
    me, info, bad = build_mesh(src, wrap, custom_opts(t, p), name + "_body")
    ob = bpy.data.objects.new(name + "_body", me); coll.objects.link(ob)
    ob["sp_role"] = "body"
    try:
        from . import qp_forms as qf
        if hasattr(wrap, 'T'):
            hw, hh = info['size'][0] / 2, info['size'][1] / 2
            D = np.array([(hw * math.cos(a), hh * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 64, endpoint=False)])
            info['warnings'] = info['warnings'] + qf.footprint_warnings(wrap, hw, hh, 2.0, 60.0, D=D)
    except Exception:
        pass
    if bad and len(bad) and len(me.polygons):
        at = me.attributes.new("qp_bad", 'INT', 'FACE'); vals = np.zeros(len(me.polygons), np.int32); vals[[i for i in bad if i < len(vals)]] = 1
        at.data.foreach_set('value', vals)
    ob["qp_type"] = json.dumps(info)
    return ob, [], []


def register_all(register_type):
    register_type('CUSTOM', "Custom Mesh", "your own mesh (modelled flat in XY, +Z up): rigid, fully conformed, or rigid parts on a conforming base", build_custom)
