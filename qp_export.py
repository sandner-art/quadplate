# SPDX-License-Identifier: GPL-3.0-or-later
"""v0.8 Finalize / Export Prep: bake QuadPlate results into game-ready meshes.

bake (modifiers applied, world space) -> per-plate weld -> optional join -> clean (degenerate faces, interior faces,
hole filling) -> watertight / manifold report -> optional triangulation -> plate IDs (face attribute _PLATE_ID, colour
attribute PlateID, optional material per element kind) -> UVs (seams at plate borders + sharp angles, unwrap, pack,
texel density report) -> normals (smooth + sharp-by-angle + optional Weighted Normal) -> optional LODs -> FBX / GLB
export -> re-import check. Sources are never modified: everything is built on new mesh data."""
import math, json, os, time, colorsys
import bpy, bmesh
import numpy as np
from mathutils import Vector
from . import qp_union as qunion

KIND_MATS = dict(BODY="M_Plate", PART="M_Part", TUBE="M_Tube", POD="M_Pod", FORM="M_Form", PIPE="M_Pipe", HULL="M_Hull", OTHER="M_Other")


def element_kind(ob, prop):
    if ob.get("qp_pipe_info") is not None or ob.get("qp_pipe"): return "PIPE"
    if ob.get("qp_type"):
        try: t = json.loads(ob["qp_type"]).get("type", "")
        except Exception: t = ""
        if t in ("TUBE", "POD", "FORM"): return t
    if ob.get("sp_role") == "part": return "PART"
    q = getattr(ob, prop, None)
    if q is not None and q.is_panel: return "BODY"
    if ob.name.endswith("_Hull") or ob.get("qp_merge_report"): return "HULL"
    return "OTHER"


def _plate_color(i):
    h = (i * 0.618033988749895) % 1.0
    return colorsys.hsv_to_rgb(h, 0.65, 0.95) + (1.0,)


def shell_stats(bm):
    """closed shells, open boundary edges, non-manifold edges, wire edges"""
    seen = set(); shells = closed = 0
    for f in bm.faces:
        if f.index in seen: continue
        shells += 1; st = [f]; open_ = False; seen.add(f.index)
        while st:
            x = st.pop()
            for e in x.edges:
                if len(e.link_faces) != 2: open_ = True
                for g in e.link_faces:
                    if g.index not in seen: seen.add(g.index); st.append(g)
        closed += 0 if open_ else 1
    nb = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    nm = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    wire = sum(1 for e in bm.edges if not e.link_faces)
    return dict(shells=shells, closed_shells=closed, boundary_edges=nb, nonmanifold_edges=nm, wire_edges=wire,
                faces=len(bm.faces), tris=sum(1 for f in bm.faces if len(f.verts) == 3),
                quads=sum(1 for f in bm.faces if len(f.verts) == 4), ngons=sum(1 for f in bm.faces if len(f.verts) > 4))


def gather_sources(objs, include_parts=True):
    out = []
    for o in objs:
        if o.type in ('MESH', 'CURVE') and o not in out: out.append(o)
        if include_parts:
            for c in o.children_recursive:
                if c.type == 'MESH' and c not in out and c.visible_get(): out.append(c)
    return out


def bake_bmesh(context, sources, prop, opts):
    """one bmesh with all sources in world space, a face int layer _PLATE_ID and material slots merged"""
    dg = context.evaluated_depsgraph_get()
    bm = bmesh.new(); pid = bm.faces.layers.int.new("_PLATE_ID"); kind_l = bm.faces.layers.int.new("_KIND")
    mats = []; kinds = list(KIND_MATS); info = []
    for i, ob in enumerate(sources):
        ev = ob.evaluated_get(dg) if opts.get("apply_modifiers", True) else ob
        me = ev.to_mesh()
        try:
            b2 = bmesh.new(); b2.from_mesh(me); b2.transform(ob.matrix_world)
            if opts.get("weld", 0.0) > 0: bmesh.ops.remove_doubles(b2, verts=b2.verts, dist=opts["weld"])
            remap = []
            for m in me.materials:
                if m is not None and m not in mats: mats.append(m)
                remap.append(mats.index(m) if m is not None else 0)
            k = element_kind(ob, prop)
            for f in b2.faces: f.material_index = remap[f.material_index] if f.material_index < len(remap) else 0
            tmp = bpy.data.meshes.new("_qp_tmp"); b2.to_mesh(tmp); b2.free()
            n0 = len(bm.faces); bm.from_mesh(tmp); bpy.data.meshes.remove(tmp)
            bm.faces.ensure_lookup_table()
            for f in bm.faces[n0:]: f[pid] = i; f[kind_l] = kinds.index(k)
            info.append(dict(name=ob.name, kind=k, faces=len(bm.faces) - n0))
        finally:
            ev.to_mesh_clear()
    return bm, mats, info


def clean(bm, opts, rep):
    n0 = len(bm.faces)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-7)
    rep["degenerate_removed"] = n0 - len(bm.faces)
    # stitched selection patches / work surfaces are separate objects sharing an open border: weld those borders together
    bv = list({v for e in bm.edges if e.is_boundary for v in e.verts})
    if bv:
        nv = len(bm.verts); bmesh.ops.remove_doubles(bm, verts=bv, dist=max(opts.get("weld", 0.0), opts.get("border_weld", 1e-4)))
        rep["border_verts_welded"] = nv - len(bm.verts)
    if opts.get("remove_interior", True):
        inner = [f for f in bm.faces if all(len(e.link_faces) > 2 for e in f.edges)]
        bmesh.ops.delete(bm, geom=inner, context='FACES'); rep["interior_faces_removed"] = len(inner)
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context='VERTS'); rep["loose_verts_removed"] = len(loose)
    if opts.get("fill_holes", True):
        be = [e for e in bm.edges if e.is_boundary]
        if be:
            res = bmesh.ops.holes_fill(bm, edges=be, sides=opts.get("fill_max_sides", 64))
            newf = res.get("faces", [])
            big = [f for f in newf if len(f.verts) > 4]
            if big: bmesh.ops.triangulate(bm, faces=big, quad_method='BEAUTY', ngon_method='BEAUTY')
            rep["holes_filled"] = len(newf)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


def mark_seams(me, angle_deg, rep=None, split_axis='NONE'):
    """UV seams on plate borders, sharp angles and open borders; seams already on the sources are kept.
    Then every island that is not a disc (closed tubes, pipe runs, rings, balls) gets a minimal cut graph so it can unfold
    without overlaps: spanning tree over the island's faces, the left-over edges pruned back to the cuts that are needed."""
    bm = bmesh.new(); bm.from_mesh(me); pid = bm.faces.layers.int.get("_PLATE_ID")
    lim = math.cos(math.radians(angle_deg)); n = 0
    for e in bm.edges:
        lf = e.link_faces
        s = e.seam or len(lf) != 2 or (pid is not None and lf[0][pid] != lf[1][pid]) or lf[0].normal.dot(lf[1].normal) < lim
        e.seam = s
    if split_axis in ('X', 'Y', 'Z'): split_large_islands(bm, "XYZ".index(split_axis), rep)
    cost = None
    if split_axis in ('AUTO', 'AUTO_X'):
        # v0.10: symmetry plane (optional), then visibility-weighted cut paths (undersides / creases first)
        if split_axis == 'AUTO_X': split_large_islands(bm, 0, rep)
        from . import qp_uv
        bm.edges.ensure_lookup_table(); bm.normal_update()
        cost = {e.index: qp_uv.edge_cost(e) for e in bm.edges}
    added = cut_islands(bm, cost)
    n = sum(1 for e in bm.edges if e.seam)
    if rep is not None: rep["seams_added_for_islands"] = added
    bm.to_mesh(me); bm.free(); return n


def islands(bm):
    seen = set(); out = []
    for f0 in bm.faces:
        if f0.index in seen: continue
        st = [f0]; seen.add(f0.index); faces = [f0]
        while st:
            f = st.pop()
            for e in f.edges:
                if e.seam or len(e.link_faces) != 2: continue
                g = e.link_faces[0] if e.link_faces[1] is f else e.link_faces[1]
                if g.index not in seen: seen.add(g.index); st.append(g); faces.append(g)
        out.append(faces)
    return out


def split_large_islands(bm, axis, rep=None, share=0.2):
    """big smooth hulls unfold badly as one island: cut every island holding more than `share` of the area along the
    plane through its centre across `axis` (a symmetric body splits into its two mirror halves)"""
    isl = islands(bm); tot = sum(f.calc_area() for f in bm.faces) or 1.0; n = 0
    for faces in isl:
        ar = sum(f.calc_area() for f in faces)
        if ar < share * tot: continue
        c = sum((f.calc_center_median()[axis] * f.calc_area() for f in faces)) / ar
        fs = set(faces); side = {f: f.calc_center_median()[axis] >= c for f in faces}
        for f in faces:
            for e in f.edges:
                lf = e.link_faces
                if len(lf) == 2 and lf[0] in fs and lf[1] in fs and side[lf[0]] != side[lf[1]] and not e.seam: e.seam = True; n += 1
    if rep is not None: rep["seams_split_plane"] = n


def cut_islands(bm, cost=None):
    """open every UV island into a disc: islands with several boundary loops (or seam slits) get the shortest edge paths
    joining the loops; closed islands get one path between two far vertices. Returns the number of edges added."""
    bm.faces.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.verts.ensure_lookup_table()
    seen = set(); added = 0

    def bfs(srcs, verts, stop):
        if cost is not None:                       # v0.10 AUTO seams: visibility-weighted shortest paths
            from . import qp_uv
            return qp_uv.dijkstra(bm, srcs, verts, stop, cost)
        prev = {v: None for v in srcs}; q = list(srcs); last = q[-1] if q else None
        for x in q:
            last = x
            if stop is not None and x in stop and prev[x] is not None: return x, prev
            for e in bm.verts[x].link_edges:
                y = e.other_vert(bm.verts[x]).index
                if y in verts and y not in prev: prev[y] = (x, e); q.append(y)
        return (None if stop is not None else last), prev

    for f0 in bm.faces:
        if f0.index in seen: continue
        st = [f0]; seen.add(f0.index); faces = [f0]
        while st:
            f = st.pop()
            for e in f.edges:
                if e.seam or len(e.link_faces) != 2: continue
                g = e.link_faces[0] if e.link_faces[1] is f else e.link_faces[1]
                if g.index not in seen: seen.add(g.index); st.append(g); faces.append(g)
        verts = {v.index for f in faces for v in f.verts}
        border = {e for f in faces for e in f.edges if e.seam or len(e.link_faces) != 2}
        # boundary components (union-find over border edges)
        par = {}
        def find(x):
            while par[x] != x: par[x] = par[par[x]]; x = par[x]
            return x
        for e in border:
            a_, b_ = e.verts[0].index, e.verts[1].index
            par.setdefault(a_, a_); par.setdefault(b_, b_); ra, rb = find(a_), find(b_)
            if ra != rb: par[ra] = rb
        comps = {}
        for v in par: comps.setdefault(find(v), set()).add(v)
        comps = list(comps.values())
        path_edges = []
        if not comps:
            if len(faces) < 2: continue
            a_, _ = bfs([next(iter(verts))], verts, None); b_, prev = bfs([a_], verts, None)
            x = b_
            while prev[x] is not None: x, e = prev[x]; path_edges.append(e)
        else:
            merged = set(comps[0]); rest = comps[1:]
            while rest:
                owner = {v: k for k, c in enumerate(rest) for v in c}
                hit, prev = bfs(list(merged), verts, set(owner))
                if hit is None: break
                x = hit; pv = []
                while prev[x] is not None: x, e = prev[x]; path_edges.append(e); pv.append(x)
                k = owner[hit]; merged |= rest[k]; merged.update(pv); rest.pop(k)
        for e in path_edges:
            if not e.seam: e.seam = True; added += 1
    return added


def _activate(context, ob):
    vl = context.view_layer
    if context.mode != 'OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
    for o in vl.objects:
        if o is not None and o.select_get(): o.select_set(False)
    ob.select_set(True); vl.objects.active = ob


def strip_internal_uv(me, fresh=False):
    """the generator keeps per-corner FLOAT2 attributes (qp_cage_st ...) that Blender lists as UV maps; on the joined
    asset one of them could end up as the active UV map. Remove them; with fresh=True keep a single new 'UVMap'."""
    gone = [a.name for a in me.attributes if a.domain == 'CORNER' and a.data_type == 'FLOAT2' and a.name.startswith("qp_")]
    for n in gone:
        a = me.attributes.get(n)
        if a is not None: me.attributes.remove(a)
    if fresh:
        for u in list(me.uv_layers): me.uv_layers.remove(u)
        me.uv_layers.new(name="UVMap")
    if me.uv_layers:
        u = me.uv_layers.get("UVMap") or me.uv_layers[0]; me.uv_layers.active = u; u.active_render = True
    return gone


def unwrap(context, ob, opts, rep):
    me = ob.data
    rep["uv_layers_removed"] = strip_internal_uv(me, fresh=True)
    rep["seams"] = mark_seams(me, opts.get("uv_angle", 60.0), rep, opts.get("uv_split", "NONE"))
    _activate(context, ob)
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.unwrap(method='CONFORMAL' if opts.get("uv_method") == 'CONFORMAL' else 'ANGLE_BASED', margin=0.0)
        bpy.ops.uv.select_all(action='SELECT')
        try: bpy.ops.uv.average_islands_scale()
        except Exception: pass
        bpy.ops.uv.pack_islands(margin=opts.get("uv_margin", 0.005), rotate=True)
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
    from . import qp_uv
    t_ = time.perf_counter()
    if opts.get("uv_split", "NONE") in ('AUTO', 'AUTO_X'): qp_uv.auto_stretch(context, ob, opts, rep)
    if opts.get("uv_repair", True): qp_uv.repair_overlaps(context, ob, opts, rep)
    rep["uv_passes_ms"] = round((time.perf_counter() - t_) * 1000, 1)
    if opts.get("uv_metrics", True):
        try: rep["uv_metrics"] = qp_uv.metrics(context, ob, opts.get("tex_size", 2048))
        except Exception as ex: rep["uv_metrics"] = dict(error=f"{type(ex).__name__}: {ex}")
    rep["seams"] = sum(1 for e in ob.data.edges if e.use_seam)
    me = ob.data
    # texel density (px per metre at the texture size) and island count
    uv = np.zeros(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    a3 = a2 = 0.0
    for p in me.polygons:
        li = list(p.loop_indices); q = uv[li]
        a2 += 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1))); a3 += p.area
    ts = opts.get("tex_size", 2048)
    dens = math.sqrt(a2 / a3) * ts if a3 > 0 else 0.0
    rep["uv"] = dict(coverage=round(a2, 4), texel_density_px_per_m=round(dens, 1), texture=ts,
                     target_px_per_m=opts.get("texel_density", 0.0))
    tgt = opts.get("texel_density", 0.0)
    if tgt and dens > 1e-9:
        if tgt < dens:                                   # scale islands down around the origin to hit the target
            f = tgt / dens; uv *= f; me.uv_layers.active.data.foreach_set("uv", uv.ravel()); rep["uv"]["scaled_to_target"] = round(f, 4)
            rep["uv"]["texel_density_px_per_m"] = round(tgt, 1)
        else:
            need = (tgt / dens) ** 2
            rep["uv"]["note"] = f"target {tgt:.0f} px/m needs {need:.1f}x the UV area: use a {int(ts * math.ceil(math.sqrt(need)))} px texture or UDIM tiles"


def apply_normals(context, ob, opts):
    me = ob.data
    for p in me.polygons: p.use_smooth = opts.get("normals", 'WEIGHTED') != 'FLAT'
    if opts.get("normals", 'WEIGHTED') == 'FLAT': return
    bm = bmesh.new(); bm.from_mesh(me); lim = math.cos(math.radians(opts.get("sharp_angle", 40.0)))
    for e in bm.edges:
        lf = e.link_faces
        e.smooth = not (len(lf) == 2 and lf[0].normal.dot(lf[1].normal) < lim)
    bm.to_mesh(me); bm.free()
    if opts.get("normals") == 'WEIGHTED':
        m = ob.modifiers.new("QP_WeightedNormal", 'WEIGHTED_NORMAL'); m.keep_sharp = True; m.weight = 50
        bake_modifiers(context, ob)


def bake_modifiers(context, ob):
    """apply all modifiers of ob without operators (no mode / context requirements)"""
    dg = context.evaluated_depsgraph_get(); dg.update()
    new = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    old = ob.data; ob.modifiers.clear(); ob.data = new; new.name = old.name
    if old.users == 0: bpy.data.meshes.remove(old)


def make_lods(context, ob, ratios, rep):
    out = []
    for i, r in enumerate(ratios, start=1):
        me2 = ob.data.copy(); o2 = bpy.data.objects.new(f"{ob.name}_LOD{i}", me2)
        for c in ob.users_collection: c.objects.link(o2)
        o2.matrix_world = ob.matrix_world
        m = o2.modifiers.new("QP_LOD", 'DECIMATE'); m.ratio = r; m.use_collapse_triangulate = False
        bake_modifiers(context, o2); me2 = o2.data
        out.append(o2); rep.setdefault("lods", []).append(dict(name=o2.name, ratio=r, faces=len(me2.polygons)))
    return out


def export_files(context, objs, path_noext, fmt, triangulate, rep):
    files = []
    for o in context.view_layer.objects: o.select_set(False)
    for o in objs: o.select_set(True)
    context.view_layer.objects.active = objs[0]
    if fmt in ('FBX', 'BOTH'):
        fp = path_noext + ".fbx"
        bpy.ops.export_scene.fbx(filepath=fp, use_selection=True, object_types={'MESH'}, apply_unit_scale=True,
                                 apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Z', axis_up='Y',
                                 mesh_smooth_type='OFF', use_mesh_modifiers=True, use_triangles=triangulate,
                                 use_tspace=True, add_leaf_bones=False, bake_anim=False, use_custom_props=False)
        files.append(fp)
    if fmt in ('GLB', 'BOTH'):
        fp = path_noext + ".glb"
        bpy.ops.export_scene.gltf(filepath=fp, export_format='GLB', use_selection=True, export_apply=True, export_yup=True,
                                  export_texcoords=True, export_normals=True, export_tangents=True, export_materials='EXPORT',
                                  export_vertex_color='ACTIVE', export_attributes=True)
        files.append(fp)
    rep["files"] = [dict(path=f, bytes=os.path.getsize(f)) for f in files]
    return files


def reimport_check(context, files, expect, rep):
    """import every exported file into a temporary collection and compare counts / bounds; then remove it"""
    res = []
    for fp in files:
        before = set(bpy.data.objects); bm_before = set(bpy.data.meshes); mat_before = set(bpy.data.materials)
        try:
            if fp.endswith(".fbx"):
                # Blender 5.x: the native importer (wm.fbx_import); the Python importer is legacy
                try: bpy.ops.wm.fbx_import(filepath=fp); d0 = "native"
                except (AttributeError, KeyError): bpy.ops.import_scene.fbx(filepath=fp); d0 = "legacy"
            else: bpy.ops.import_scene.gltf(filepath=fp)
            new = [o for o in set(bpy.data.objects) - before if o.type == 'MESH']
            d = dict(file=os.path.basename(fp), objects=len(new))
            if fp.endswith(".fbx"): d["importer"] = d0
            if new:
                verts = sum(len(o.data.vertices) for o in new); faces = sum(len(o.data.polygons) for o in new)
                tris = sum(sum(p.loop_total - 2 for p in o.data.polygons) for o in new)
                co = np.vstack([np.array([o.matrix_world @ v.co for v in o.data.vertices]) for o in new])
                ext = np.sort(co.max(0) - co.min(0))
                d.update(verts=verts, faces=faces, tris=tris, uv_layers=min(len(o.data.uv_layers) for o in new),
                         extent_sorted=[round(float(x), 4) for x in ext])
                # topology per imported object (LODs overlap the main mesh, so never merge across objects)
                tot = {}
                for o in new:
                    bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
                    st = shell_stats(bm); bm.free()
                    for k_, v_ in st.items():
                        if k_ not in ("tris", "quads", "ngons", "faces"): tot[k_] = tot.get(k_, 0) + v_
                d.update(tot); d["per_object"] = {o.name: len(o.data.polygons) for o in new}
                d["tris_match"] = d["tris"] == expect["tris"]
                d["extent_match"] = bool(np.allclose(ext, expect["extent_sorted"], atol=1e-3 + 1e-3 * max(expect["extent_sorted"])))
            res.append(d)
        except Exception as e:
            res.append(dict(file=os.path.basename(fp), error=f"{type(e).__name__}: {e}"))
        finally:
            for o in set(bpy.data.objects) - before: bpy.data.objects.remove(o, do_unlink=True)
            for m in set(bpy.data.meshes) - bm_before:
                if m.users == 0: bpy.data.meshes.remove(m)
            for m in set(bpy.data.materials) - mat_before:
                if m.users == 0: bpy.data.materials.remove(m)
    rep["reimport"] = res


def boolean_fallback(context, bm, failed, grp):
    """shells the stitcher could not handle: union them with Blender's exact boolean (in place on bm). Every failed
    source is its own operand object in one collection (Collection operand), so overlapping failed items are unioned
    with each other too, without the slow whole-mesh self-intersection mode."""
    names = {f["name"] for f in failed}; pids = sorted({i for i, s_ in enumerate(grp) if s_.name in names})
    out = dict(elements=sorted(names))
    t0 = time.perf_counter(); made = []
    try:
        # operand of a failed element = every connected shell holding its faces (v0.10: children already stitched onto
        # it travel with it, so the operand stays closed)
        pl0 = bm.faces.layers.int.get("_PLATE_ID"); opl = bm.faces.layers.int.get("_QP_OP") or bm.faces.layers.int.new("_QP_OP")
        cid = qunion._components(bm); comp_op = {}
        import collections
        big = collections.Counter(cid.values()).most_common(1)[0][0] if cid else None     # the base skin never is an operand
        for f in bm.faces:
            # one operand per connected shell (not per source): shells of one source that cut each other (railing posts
            # through rails, a junction ball over pipe ends) are unioned with each other by the collection boolean too
            if f[pl0] in pids and cid[f] not in comp_op and cid[f] != big: comp_op[cid[f]] = len(comp_op) + 1
        for f in bm.faces: f[opl] = comp_op.get(cid[f], 0)
        me_all = bpy.data.meshes.new("_qp_u_all"); bm.to_mesh(me_all); made.append(me_all)
        def part(keep, name):
            b = bmesh.new(); b.from_mesh(me_all); pl = b.faces.layers.int.get("_QP_OP")
            bmesh.ops.delete(b, geom=[f for f in b.faces if not keep(f[pl])], context='FACES')
            me = bpy.data.meshes.new(name); b.to_mesh(me); b.free(); made.append(me)
            ob = bpy.data.objects.new(name, me); return ob
        coll = bpy.data.collections.new("_qp_u_ops"); context.scene.collection.children.link(coll)
        ob = part(lambda p: p == 0, "_qp_u_base"); context.scene.collection.objects.link(ob)
        ops = [part(lambda p, q=q: p == q + 1, f"_qp_u_el{q}") for q in sorted(set(v - 1 for v in comp_op.values()))]
        for o in ops: coll.objects.link(o)
        m = ob.modifiers.new("U", 'BOOLEAN'); m.operation = 'UNION'; m.solver = 'EXACT'
        m.operand_type = 'COLLECTION'; m.collection = coll
        bake_modifiers(context, ob)
        bm.clear(); bm.from_mesh(ob.data)
        if bm.faces.layers.int.get("_QP_OP"): bm.faces.layers.int.remove(bm.faces.layers.int.get("_QP_OP"))
        for o in [ob] + ops: bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(coll)
        out["ok"] = True
    except Exception as e:
        out["ok"] = False; out["error"] = f"{type(e).__name__}: {e}"
    for me in made:
        try:
            if me.users == 0: bpy.data.meshes.remove(me)
        except ReferenceError: pass
    out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return out


def finalize(context, objs, prop, opts):
    vl = context.view_layer; keep_sel = [o for o in vl.objects if o.select_get()]; keep_act = vl.objects.active
    try:
        return _finalize(context, objs, prop, opts)
    finally:
        for o in vl.objects:
            if o.select_get(): o.select_set(False)
        for o in keep_sel:
            if o.name in vl.objects: o.select_set(True)
        if keep_act is not None and keep_act.name in vl.objects: vl.objects.active = keep_act


def repair_nonmanifold(bm, dist=2.5e-4, rounds=3):
    """the exact boolean can leave a few micro edges shared by 4 faces where its operand met the skin almost tangentially:
    weld the vertices around them, dissolve the degenerate faces, and as a last step cut the few faces out and fill the
    hole again - a local fix (a handful of faces) instead of sending every element through the boolean"""
    out = dict(before=sum(1 for e in bm.edges if len(e.link_faces) > 2))
    for _ in range(rounds):
        nme = [e for e in bm.edges if e.is_valid and len(e.link_faces) > 2]
        if not nme: break
        vs = {v for e in nme for v in e.verts}
        vs |= {w for v in list(vs) for e in v.link_edges for w in e.verts}
        bmesh.ops.remove_doubles(bm, verts=list(vs), dist=dist)
        nme = [e for e in bm.edges if len(e.link_faces) > 2]
        if not nme: break
        bmesh.ops.dissolve_degenerate(bm, dist=dist, edges=list({x for e in nme for v in e.verts for x in v.link_edges}))
        nme = [e for e in bm.edges if len(e.link_faces) > 2]
        if not nme: break
        fs = {f for e in nme for f in e.link_faces}
        bmesh.ops.delete(bm, geom=list(fs), context='FACES_ONLY')
        loose = [e for e in bm.edges if not e.link_faces]
        if loose: bmesh.ops.delete(bm, geom=loose, context='EDGES')
        loose_v = [v for v in bm.verts if not v.link_edges]
        if loose_v: bmesh.ops.delete(bm, geom=loose_v, context='VERTS')
        bd = [e for e in bm.edges if e.is_boundary]
        if bd: bmesh.ops.holes_fill(bm, edges=bd, sides=0)
    out["after"] = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    out["boundary"] = sum(1 for e in bm.edges if e.is_boundary)
    return out


def _finalize(context, objs, prop, opts):
    t0 = time.perf_counter(); rep = dict(options={k: v for k, v in opts.items() if k != "filepath"})
    if context.mode != 'OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
    sources = gather_sources(objs, opts.get("include_parts", True))
    if not sources: raise ValueError("Finalize: select the hull and / or QuadPlate panels first")
    name = opts.get("prefix", "SM_") + opts.get("name", "Asset")
    groups = [sources] if opts.get("mode", 'JOIN') == 'JOIN' else [[s] for s in sources]
    coll = bpy.data.collections.get(name + "_Export") or bpy.data.collections.new(name + "_Export")
    if coll.name not in context.scene.collection.children: context.scene.collection.children.link(coll)
    outs = []; rep["meshes"] = []
    for gi, grp in enumerate(groups):
        r = {}
        tm = {}; tq = time.perf_counter()
        def lap(k):
            nonlocal tq; t_ = time.perf_counter(); tm[k] = round((t_ - tq) * 1000, 1); tq = t_
        bm, mats, info = bake_bmesh(context, grp, prop, opts); lap("bake")
        r["sources"] = info; r["before"] = shell_stats(bm)
        clean(bm, opts, r); lap("clean")
        if opts.get("union", False):
            lvl = opts.get("level_fn")
            els = [dict(pid=i, level=(lvl(s_) if lvl else 1), name=s_.name) for i, s_ in enumerate(grp)
                   if element_kind(s_, prop) not in ("OTHER", "HULL")]
            fb = opts.get("union_fallback", True); el_p = {e["pid"] for e in els}
            snap = bpy.data.meshes.new("_qp_u_snap"); bm.to_mesh(snap)
            force = set(); attempts = []
            try:
                n_att = 5
                for att in range(n_att):
                    if att: bm.clear(); bm.from_mesh(snap)
                    # last resort: every element through Blender's exact boolean - always manifold
                    frc = el_p if att == n_att - 1 else force
                    qunion.union_bmesh(bm, els, dict(eps=opts.get("union_eps", 0.0004), margin=opts.get("union_margin", 1.0),
                                                     fillet=opts.get("union_fillet", 0.0), force=frc,
                                                     top_down=opts.get("union_stack_order", 'TOP_DOWN') == 'TOP_DOWN'), r)
                    if r["union"]["failed"] and fb:
                        r["union"]["fallback"] = boolean_fallback(context, bm, r["union"]["failed"], grp)
                    pl_ = bm.faces.layers.int.get("_PLATE_ID")
                    nme = [e for e in bm.edges if len(e.link_faces) > 2]
                    if nme:
                        rp = repair_nonmanifold(bm); r["union"].setdefault("repair", []).append(rp)
                        nme = [e for e in bm.edges if len(e.link_faces) > 2]
                    bde = [e for e in bm.edges if e.is_boundary]
                    nm_p = {f[pl_] for e in nme + bde for f in e.link_faces if pl_ is not None and f[pl_] in el_p}
                    attempts.append(dict(attempt=att + 1, forced=len(frc), nonmanifold=len(nme), boundary=len(bde),
                                         self_union=r["union"].get("self_union"), failed_names=[f_["name"] + ": " + f_.get("why", "")[:70] for f_ in r["union"]["failed"]][:12], hist=[(h_["round"], h_["moved_to_boolean"], h_.get("folded")) for h_ in r["union"].get("history", [])], bd_at=[[round(c, 3) for c in (e.verts[0].co + e.verts[1].co) / 2] for e in bde[:4]], stitched=r["union"].get("stitched", 0),
                                         failed=len(r["union"]["failed"]), nm_elements=sorted(grp[p_].name for p_ in nm_p),
                                         nm_other=sum(1 for e in nme if not any(f[pl_] in el_p for f in e.link_faces)),
                                         nm_detail=[dict(co=[round(c, 4) for c in (e.verts[0].co + e.verts[1].co) / 2], len=round(e.calc_length(), 5),
                                                         faces=[(grp[f[pl_]].name if 0 <= f[pl_] < len(grp) else f[pl_], len(f.verts)) for f in e.link_faces])
                                                    for e in nme[:8]]))
                    if (not nme and not bde) or not fb: break
                    # the boolean met a stitched junction edge-on: send those elements through the boolean too
                    # v0.11: also the elements around those edges (2 face rings): the open edges often come from the boolean
                    # meeting a NEIGHBOUR's stitched junction there - one retry instead of several
                    near_f = {f for e in nme + bde for f in e.link_faces}
                    for _ in range(2):
                        near_f |= {g for f in list(near_f) for v in f.verts for g in v.link_faces}
                    grow = nm_p | {f[pl_] for f in near_f if pl_ is not None and f[pl_] in el_p}
                    force = force | grow if grow - force else set(el_p)
            finally:
                bpy.data.meshes.remove(snap)
            r["union"]["attempts"] = attempts
            r["union_quality"] = qunion.quality(bm, isect=opts.get("union_check", True)); lap("union")
        if opts.get("triangulate", False): bmesh.ops.triangulate(bm, faces=bm.faces, quad_method='BEAUTY', ngon_method='BEAUTY')
        r["after"] = shell_stats(bm)
        nm = name if len(groups) == 1 else f"{name}_{grp[0].name}"
        me = bpy.data.meshes.new(nm); bm.to_mesh(me); bm.free()
        if opts.get("materials", 'KEEP') == 'KIND':
            me.materials.clear(); kind_at = me.attributes["_KIND"].data; kinds = list(KIND_MATS); used = {}
            for p in me.polygons:
                k = kinds[kind_at[p.index].value]
                if k not in used:
                    m = bpy.data.materials.get(KIND_MATS[k]) or bpy.data.materials.new(KIND_MATS[k]); me.materials.append(m); used[k] = len(used)
                p.material_index = used[k]
        else:
            for m in mats: me.materials.append(m)
        if opts.get("plate_colors", True):
            ca = me.color_attributes.new("PlateID", 'BYTE_COLOR', 'CORNER'); pa = me.attributes["_PLATE_ID"].data
            cols = np.zeros((len(me.loops), 4))
            for p in me.polygons:
                c = _plate_color(pa[p.index].value)
                for li in p.loop_indices: cols[li] = c
            ca.data.foreach_set("color", cols.ravel()); me.color_attributes.active_color = ca
        ob = bpy.data.objects.new(nm, me); coll.objects.link(ob); ob["qp_export_of"] = [s.name for s in grp]; lap("mesh_materials_colors")
        if opts.get("uv", True): unwrap(context, ob, opts, r)
        else: strip_internal_uv(ob.data)
        lap("uv"); apply_normals(context, ob, opts); lap("normals")
        st_ = bmesh.new(); st_.from_mesh(ob.data); r["final"] = shell_stats(st_); st_.free()
        r["watertight"] = r["final"]["boundary_edges"] == 0 and r["final"]["nonmanifold_edges"] == 0
        r["name"] = ob.name
        outs.append(ob); rep["meshes"].append(r)
        if opts.get("lods"): outs += make_lods(context, ob, opts["lods"], r)
        lap("lods"); r["timing_ms"] = tm
    exp = opts.get("export", 'NONE')
    if exp != 'NONE':
        d = bpy.path.abspath(opts.get("filepath") or "//")
        if not d or d == "//": raise ValueError("Finalize: choose an export folder (or save the .blend first)")
        os.makedirs(d, exist_ok=True)
        te = time.perf_counter(); files = export_files(context, outs, os.path.join(d, name), exp, opts.get("triangulate", False), rep)
        rep["export_ms"] = round((time.perf_counter() - te) * 1000, 1); te = time.perf_counter()
        if opts.get("verify", True):
            co = np.vstack([np.array([o.matrix_world @ v.co for v in o.data.vertices]) for o in outs])
            ext = np.sort(co.max(0) - co.min(0))
            expect = dict(tris=sum(sum(p.loop_total - 2 for p in o.data.polygons) for o in outs), extent_sorted=[float(x) for x in ext],
                          per_object={o.name: len(o.data.polygons) for o in outs})
            rep["expected"] = expect
            reimport_check(context, files, expect, rep); rep["verify_ms"] = round((time.perf_counter() - te) * 1000, 1)
    rep["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    txt = bpy.data.texts.get("QuadPlate_Export_Report.json") or bpy.data.texts.new("QuadPlate_Export_Report.json")
    txt.clear(); txt.write(json.dumps(rep, indent=1, default=str))
    for o in outs: o["qp_export_report"] = json.dumps(dict(watertight=rep["meshes"][0].get("watertight"), ms=rep["ms"]))
    return outs, rep
